"""Fixed POD/GNN/decoder S3 inputs through existing production HTTP routes."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import jsonschema
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_production_inputs import S3InputError
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_chain(root, *, invalid_data=None):
    sample = ROOT / "sample_data/minimal_field_chain"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    for artifact in request["data_bindings"].values():
        assert artifact["metadata"]["contract_id"] == "annulus-field-pairs-v1"
        artifact["uri"] = "s3://test-bucket/data/chain.npz?versionId=v1"
    content = (sample / "field_training_minimal.npz").read_bytes()
    if invalid_data:
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if invalid_data == "nan":
            arrays["fields"][0, 0] = np.nan
        elif invalid_data == "rows":
            arrays["conditions"] = arrays["conditions"][:-1]
        else:
            raise ValueError("unknown synthetic field fault")
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        content = buffer.getvalue()
        for artifact in request["data_bindings"].values():
            artifact["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/chain.npz", content, "v1")
        raw = json.loads(json.dumps({"schema_version": "s3-production-service-v1",
            "profile": asdict(store.profile), "cache_root": str(root / "cache"),
            "approved_sources": [{"artifact": request["data_bindings"]["pod.snapshots"], "size_bytes": len(content)}]}))
        schema = json.loads((ROOT / "contracts/s3-production-service.schema.json").read_text("utf-8"))
        jsonschema.Draft202012Validator(schema).validate(raw)
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_explicit_field_s3_preflight_train_idempotency_and_fresh(tmp_path):
    with approved_chain(tmp_path) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and report.json()["valid"], report.text
            assert report.json()["submission_ready"], report.text
            assert len(report.json()["dataset_validations"]) == 2
            shape = report.json()["shape_validation"]
            assert {entry["binding_name"] for entry in shape["dataset_evidence"]} == {"pod.snapshots", "network.conditions"}
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{order_id}").json()["order"]
            evidence = order["s3_input_binding"]
            assert evidence["contract"] == "s3-production-input-bindings-v2"
            assert len(evidence["bindings"]) == 2
            for entry in evidence["bindings"]:
                assert entry["source"] == request["data_bindings"][entry["binding_name"]]
                assert entry["local"] == order["data_bindings"][entry["binding_name"]]
            assert len(list((tmp_path / "cache").rglob("payload.npz"))) == 1
            onnx.checker.check_model(api.get(f"/jobs/{job}/model").content)
            response = api.post(f"/jobs/{job}/retrain", json={"idempotency_key": "chain-s3-fresh", "initialization_policy": "fresh"})
            assert response.status_code == 202, response.text
            fresh_id = response.json()["job_id"]
            fresh = terminal(api, fresh_id)
            assert fresh["status"] == "succeeded" and not fresh.get("source_job_id"), fresh
            fresh_order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert fresh_order["s3_input_binding"] == evidence
            assert fresh_order["configuration_source"]["job_id"] == job
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
            assert replay.json()["job_id"] == job
            assert api.get(f"/production-orders/{order_id}").json()["order"] == order
        assert request == original


def test_explicit_field_bounded_acceptance_entry(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_chain(tmp_path) as (request, config, _, _):
        result = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert result["status"] == "passed" and result["reopen_idempotency_verified"]
        assert result["component"] == "FieldChain" and not result["production_approved"]


@pytest.mark.parametrize("fault", ["missing", "split-version", "metadata", "local", "extra", "edge", "candidate", "custom", "permission"])
def test_explicit_field_unqualified_inputs_do_not_create_orders(tmp_path, fault):
    with approved_chain(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["network.conditions"]
        if fault == "missing":
            del request["data_bindings"]["network.conditions"]
        elif fault == "split-version":
            ref.update(version="v2", uri=ref["uri"].replace("v1", "v2"))
        elif fault == "metadata":
            ref["metadata"]["unreviewed"] = True
        elif fault == "local":
            ref["uri"] = next((tmp_path / "cache").rglob("payload.npz")).as_uri()
        elif fault == "extra":
            request["data_bindings"]["reconstruct.coefficients"] = json.loads(json.dumps(ref))
        elif fault == "edge":
            request["recipe_snapshot"]["edges"].pop()
        elif fault in {"candidate", "custom"}:
            request["recipe_snapshot"]["nodes"][1]["parameters"][
                "incremental" if fault == "candidate" else "component_definition"] = {}
        else:
            fixture.deny_prefix = "data/"
        preserved = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["source", "local", "mapping", "missing", "duplicate"])
def test_explicit_field_binding_verifies_every_port(tmp_path, fault):
    with approved_chain(tmp_path) as (request, _, inputs, _):
        order = inputs.bind(request, device="cpu")
        entries = order["s3_input_binding"]["bindings"]
        if fault == "source":
            entries[1]["source"]["metadata"]["unreviewed"] = True
        elif fault == "local":
            entries[1]["local"]["checksum"] = "sha256:" + "0" * 64
        elif fault == "mapping":
            entries[1]["mapping_checksum"] = "sha256:" + "0" * 64
        elif fault == "missing":
            entries.pop()
        else:
            entries[1] = json.loads(json.dumps(entries[0]))
        with pytest.raises(S3InputError):
            inputs.verify(order, device="cpu")


@pytest.mark.parametrize("fault", ["valid", "checkpoint", "permission"])
def test_explicit_field_s3_retry_preserves_pod_and_resumes_gnn(tmp_path, fault):
    with approved_chain(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 2
        backend = NodeExecutionBackendRegistry()
        backend.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backend))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed", result
        pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1
        if fault == "checkpoint":
            (pointer.parent / manifest["checkpoint_file"]).write_bytes(b"damaged synthetic GNN checkpoint")
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / source).rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "chain-s3-retry"})
            if fault == "permission":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                events = api.get(f"/jobs/{target}/events").json()
                epochs = [e["epoch"] for e in events if e["event"] == "epoch"]
                if fault == "checkpoint":
                    assert result["status"] == "failed" and "resume rejected" in result["error"], result
                    assert epochs == []
                else:
                    assert result["status"] == "succeeded", result
                    assert result["summary"]["resumed_from_epoch"] == 1
                    assert result["summary"]["resume_source_job_id"] == source
                    assert epochs == [2]
                    stages = api.get(f"/jobs/{target}/stages").json()
                    pod = next(stage for stage in stages if stage["node_id"] == "pod")
                    assert pod["cache_validation"]["status"] == "hit", pod
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / source).rglob("*") if p.is_file()} == preserved


def test_explicit_field_s3_without_pinn_uses_same_two_port_contract(tmp_path):
    with approved_chain(tmp_path) as (request, _, inputs, _):
        request["recipe_snapshot"]["nodes"] = [node for node in request["recipe_snapshot"]["nodes"]
                                                  if node["component"] != "PINNConstraint"]
        request["acceptance_criteria"] = request["acceptance_criteria"][:2]
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and report.json()["submission_ready"], report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            result = terminal(api, response.json()["job_id"])
            assert result["status"] == "succeeded", result


@pytest.mark.parametrize("fault", ["nan", "rows", "topology"])
def test_explicit_field_approved_checksum_does_not_bypass_data_or_shape(tmp_path, fault):
    with approved_chain(tmp_path, invalid_data=None if fault == "topology" else fault) as (request, _, inputs, _):
        if fault == "topology":
            request["recipe_snapshot"]["nodes"][1]["parameters"]["n_sectors"] = 5
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                job = response.json()["job_id"]
                result = terminal(api, job)
                assert result["status"] == "failed", result
                assert not [e for e in api.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"]
                assert api.get(f"/jobs/{job}/model").status_code != 200
