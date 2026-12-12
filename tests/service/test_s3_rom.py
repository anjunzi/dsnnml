"""Standalone ROM S3 contract at production, bundle and fresh HTTP boundaries."""

import hashlib
import io
import json
import zipfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal

ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = {"KrylovReducer": "krylov", "BalancedTruncationReducer": "balanced_truncation"}
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_rom(root, component, *, data_fault=None):
    sample = ROOT / "sample_data/minimal_reduction_rom"
    request = json.loads((sample / f"production_order.{COMPONENTS[component]}.local.json").read_text("utf-8"))
    request.update(initialization_policy="fresh", idempotency_key=f"s3-{component}-synthetic")
    ref = request["data_bindings"]["reducer.lti_system"]
    ref["uri"] = "s3://test-bucket/data/lti.npz?versionId=v1"
    ref["metadata"]["contract_id"] = "continuous-lti-v1"
    content = (sample / "lti_system_minimal.npz").read_bytes()
    if data_fault:
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as source:
            matrices = {name: source[name] for name in source.files}
        if data_fault == "nan":
            matrices["A"][0, 0] = float("nan")
        elif data_fault == "shape":
            matrices["B"] = matrices["B"][:-1]
        elif data_fault == "missing":
            matrices.pop("D")
        elif data_fault == "unstable":
            matrices["A"] = np.eye(8)
        elif data_fault == "feedthrough":
            matrices["D"][:] = 1
        elif data_fault == "early_krylov":
            matrices = {"A": -np.eye(8), "B": np.ones((8, 1)),
                        "C": np.ones((1, 8)), "D": np.zeros((1, 1))}
        elif data_fault in {"mimo", "mimo_output"}:
            matrices["B"] = np.concatenate((matrices["B"], 2 * matrices["B"]), axis=1)
            if data_fault == "mimo_output":
                matrices["C"] = np.concatenate((matrices["C"], 2 * matrices["C"]), axis=0)
                ref["metadata"]["outputs"] = 2
            matrices["D"] = np.zeros((matrices["C"].shape[0], 2))
            ref["metadata"]["inputs"] = 2
        else:
            raise ValueError("unknown synthetic ROM fault")
        buffer = io.BytesIO()
        np.savez(buffer, **matrices)
        content = buffer.getvalue()
        ref["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/lti.npz", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"),
               "approved_sources": [{"artifact": ref, "size_bytes": len(content)}]}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


@pytest.mark.parametrize("component", COMPONENTS)
def test_rom_s3_preflight_reduction_bundle_fresh_and_reopen(tmp_path, component):
    with approved_rom(tmp_path, component) as (request, _, inputs, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert preview.json()["dataset_validations"][0]["contract_id"] == "continuous-lti-v1"
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "succeeded", result
            assert result["summary"]["full_order"] == 8 and result["summary"]["reduced_order"] == 4
            assert result["summary"]["delivery_type"] == "offline_rom_bundle"
            bundle = api.get(f"/jobs/{source}/bundle")
            assert bundle.status_code == 200
            with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                assert set(archive.namelist()) == {"manifest.json", "rom.pt", "rom_matrices.npz", "report.json"}
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["component"] == component and manifest["bundle_type"] == "state_space_rom"
                for name, identity in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
            card = api.get(f"/jobs/{source}/card").json()
            assert card["training"]["mode"] == "offline_model_reduction"
            body = {"idempotency_key": "rom-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{source}/retrain", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            fresh = terminal(api, target)
            assert fresh["status"] == "succeeded" and not fresh.get("source_job_id"), fresh
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["reducer.lti_system"]
            assert order["configuration_source"]["job_id"] == source
            assert api.post(f"/jobs/{source}/retrain", json=body).json()["job_id"] == target
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202 and response.json()["idempotent_replay"]
            assert response.json()["job_id"] == source


@pytest.mark.parametrize("component", COMPONENTS)
def test_rom_s3_retry_refuses_old_stage_without_projection(tmp_path, monkeypatch, component):
    from tests.service.test_s3_rom_stage_retry import resign_rom

    with approved_rom(tmp_path, component) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        stage_path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
        resign_rom(json.loads(stage_path.read_text("utf-8")), stage_path, "projection_missing")
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"]
        assert preview.json()["issues"][0]["code"] == "ROM_RECOVERY_NOT_READY"
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rom-unqualified-retry"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "ROM_RECOVERY_NOT_READY"
        assert len(api.get("/jobs").json()["jobs"]) == 1
        response = api.post(f"/jobs/{source}/retrain", json={"idempotency_key": "rom-explicit-fresh", "initialization_policy": "fresh"})
        assert response.status_code == 202, response.text
        assert terminal(api, response.json()["job_id"])["status"] == "succeeded"
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("fault", ["permission", "cache", "version", "contract", "port", "onnx", "candidate", "search", "definition", "order"])
def test_rom_s3_rejects_unapproved_source_and_modes(tmp_path, component, fault):
    with approved_rom(tmp_path, component) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["reducer.lti_system"]
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "cache":
            next((tmp_path / "cache").rglob("*.npz")).write_bytes(b"owned corrupted cache")
        elif fault == "version":
            ref["uri"] = ref["uri"].replace("versionId=v1", "versionId=v2")
        elif fault == "contract":
            ref["metadata"].pop("contract_id")
        elif fault == "port":
            request["data_bindings"]["reducer.snapshots"] = request["data_bindings"].pop("reducer.lti_system")
        elif fault == "onnx":
            request["requested_delivery_format"] = "onnx"
        elif fault == "order":
            parameters["order"] = 8
        else:
            parameters[{"candidate": "incremental", "search": "hpo", "definition": "component_definition"}[fault]] = {}
        before = {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
            response = api.post("/production-orders", json=request)
            if fault == "order" and response.status_code == 202:
                assert terminal(api, response.json()["job_id"])["status"] == "failed"
            else:
                assert response.status_code == 422, response.text
                assert api.get("/jobs").json()["jobs"] == []
        assert before == {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("fault", ["nan", "shape", "missing", "unstable", "feedthrough"])
def test_rom_bad_matrices_never_deliver(tmp_path, component, fault):
    with approved_rom(tmp_path, component, data_fault=fault) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
        response = api.post("/production-orders", json=request)
        assert response.status_code in (202, 422), response.text
        if response.status_code == 202:
            target = response.json()["job_id"]
            assert terminal(api, target)["status"] == "failed"
            assert api.get(f"/jobs/{target}/bundle").status_code == 409


@pytest.mark.parametrize("component", COMPONENTS)
@pytest.mark.parametrize("outputs", [1, 2])
def test_rom_mimo_uses_existing_algorithm_specific_contract(tmp_path, component, outputs):
    with approved_rom(tmp_path, component, data_fault="mimo" if outputs == 1 else "mimo_output") as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200
        response = api.post("/production-orders", json=request)
        if component == "KrylovReducer":
            assert not preview.json()["submission_ready"], preview.text
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                assert terminal(api, response.json()["job_id"])["status"] == "failed"
        else:
            assert preview.json()["submission_ready"], preview.text
            assert response.status_code == 202, response.text
            result = terminal(api, response.json()["job_id"])
            assert result["status"] == "succeeded", result
            card = api.get(f"/jobs/{response.json()['job_id']}/card").json()
            assert len(card["input_variables"]) == 2
            assert len(set(card["input_variables"])) == 2
            assert len(card["output_variables"]) == outputs
            assert len(set(card["output_variables"])) == outputs


@pytest.mark.parametrize("component", COMPONENTS)
def test_rom_bounded_tool_uses_model_reduction_and_matrix_bundle(tmp_path, component):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_rom(tmp_path, component) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert report["status"] == "passed" and report["execution_mode"] == "offline_model_reduction"
        assert "training_epochs" not in report and report["bundle_sha256"]
