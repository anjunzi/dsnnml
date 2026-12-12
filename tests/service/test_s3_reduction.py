"""Independent reducer inputs at the existing production and bundle APIs."""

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
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


def _fail_before_fit(context):
    raise ValueError("synthetic POD failure before fitting")


def _failing_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _fail_before_fit))
    return registry


@contextmanager
def approved_pod(root, *, invalid_data=None):
    sample = ROOT / "sample_data/minimal_reduction_rom"
    request = json.loads((sample / "production_order.pod.local.json").read_text("utf-8"))
    request.update(initialization_policy="fresh", idempotency_key="s3-pod-synthetic")
    artifact = request["data_bindings"]["reducer.snapshots"]
    artifact["uri"] = "s3://test-bucket/data/snapshots.parquet?versionId=v1"
    artifact["metadata"]["contract_id"] = "field-snapshots-v1"
    content = (sample / "snapshots_minimal.parquet").read_bytes()
    if invalid_data:
        import pandas as pd

        frame = pd.read_parquet(io.BytesIO(content))
        if invalid_data == "nan":
            frame.iloc[0, 0] = float("nan")
        elif invalid_data == "short":
            frame = frame.iloc[:2]
        elif invalid_data == "text":
            frame["field_0"] = "not a field value"
            request["recipe_snapshot"]["nodes"][0]["parameters"]["columns"] = ["field_0"]
        else:
            raise ValueError("unknown synthetic POD data fault")
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        content = buffer.getvalue()
        artifact["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/snapshots.parquet", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"),
               "approved_sources": [{"artifact": artifact, "size_bytes": len(content)}]}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_pod_s3_preflight_fit_bundle_fresh_and_reopen(tmp_path):
    with approved_pod(tmp_path) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            assert preflight.json()["dataset_validations"][0]["contract_id"] == "field-snapshots-v1"
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            assert result["summary"]["delivery_type"] == "offline_reduction_bundle"
            # Existing chronological 80% split: floor(12 * .8) = 9.
            assert result["summary"]["train_snapshots"] == 9
            assert result["summary"]["holdout_snapshots"] == 3
            order = api.get(f"/production-orders/{order_id}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["reducer.snapshots"]
            bundle = api.get(f"/jobs/{job}/bundle")
            assert bundle.status_code == 200
            with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                assert set(archive.namelist()) == {"manifest.json", "reducer.pt", "report.json"}
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["component"] == "PODReducer"
                for name, identity in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
            card = api.get(f"/jobs/{job}/card").json()
            assert card["training"]["mode"] == "offline_fit"
            assert "rmse" not in card["evaluation"]["summary"]
            response = api.post(f"/jobs/{job}/retrain", json={
                "idempotency_key": "s3-pod-fresh", "initialization_policy": "fresh"})
            assert response.status_code == 202, response.text
            fresh = terminal(api, response.json()["job_id"])
            assert fresh["status"] == "succeeded" and not fresh.get("source_job_id"), fresh
            fresh_order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert fresh_order["s3_input_binding"] == order["s3_input_binding"]
            assert fresh_order["configuration_source"]["job_id"] == job
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["job_id"] == job and replay.json()["idempotent_replay"]
        assert request == original


def test_pod_s3_failed_retry_stays_closed_until_stage_recovery_qualified(tmp_path):
    with approved_pod(tmp_path) as (request, _, inputs, _):
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_failing_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(api, source)
            assert failed["status"] == "failed" and "synthetic POD failure" in failed["error"], failed
        before = {str(path.relative_to(jobs / source)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (jobs / source).rglob("*") if path.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "pod-retry-closed"})
            assert response.status_code == 409, response.text
            assert "POD" in response.text and "fresh" in response.text
            assert len(api.get("/jobs").json()["jobs"]) == 1
            assert len(api.get("/production-orders").json()["orders"]) == 1
            fresh = api.post(f"/jobs/{source}/retrain", json={
                "idempotency_key": "pod-after-failure-fresh", "initialization_policy": "fresh"})
            assert fresh.status_code == 202, fresh.text
            result = terminal(api, fresh.json()["job_id"])
            assert result["status"] == "succeeded" and not result.get("source_job_id"), result
        after = {str(path.relative_to(jobs / source)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (jobs / source).rglob("*") if path.is_file()}
        assert before == after


@pytest.mark.parametrize("fault", ["permission", "cache", "version", "metadata", "port", "onnx", "contract", "candidate", "search", "definition", "rom"])
def test_pod_s3_refuses_unqualified_identity_and_modes(tmp_path, fault):
    with approved_pod(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["reducer.snapshots"]
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "cache":
            next((tmp_path / "cache").rglob("*.parquet")).write_bytes(b"damaged synthetic cache")
        elif fault == "version":
            ref["uri"] = ref["uri"].replace("versionId=v1", "versionId=v2")
        elif fault == "metadata":
            ref["metadata"]["unapproved"] = True
        elif fault == "port":
            request["data_bindings"]["reducer.training_data"] = request["data_bindings"].pop("reducer.snapshots")
        elif fault == "onnx":
            request["requested_delivery_format"] = "onnx"
        elif fault == "contract":
            ref["metadata"].pop("contract_id")
        elif fault in {"candidate", "search", "definition"}:
            parameters[{"candidate": "incremental", "search": "hpo", "definition": "component_definition"}[fault]] = {}
        elif fault == "rom":
            request["recipe_snapshot"]["nodes"][0]["component"] = "KrylovReducer"
        before = {str(path): path.read_bytes() for path in (tmp_path / "cache").rglob("*") if path.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and not preflight.json()["valid"], preflight.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert before == {str(path): path.read_bytes() for path in (tmp_path / "cache").rglob("*") if path.is_file()}


@pytest.mark.parametrize("fault", ["nan", "short", "text"])
def test_pod_s3_bad_snapshots_never_deliver_bundle(tmp_path, fault):
    with approved_pod(tmp_path, invalid_data=fault) as (request, _, inputs, _):
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and not preflight.json()["submission_ready"], preflight.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                job = response.json()["job_id"]
                assert terminal(api, job)["status"] == "failed"
                assert api.get(f"/jobs/{job}/bundle").status_code == 409


def test_pod_bounded_acceptance_uses_bundle_not_epochs(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_pod(tmp_path) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert report["status"] == "passed" and report["reopen_idempotency_verified"]
        assert report["execution_mode"] == "offline_fit"
        assert "training_epochs" not in report and "training_episodes" not in report
        assert report["bundle_sha256"]
