"""CNN S3 inputs through the existing maintainer configuration and HTTP seams."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import jsonschema
import onnx  # qualified native import order before app/pandas
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from scripts.generate_cnn_nd_samples import parameters as designed_parameters
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_cnn(root, *, dimension=None):
    sample = ROOT / "sample_data" / (f"minimal_cnn_{dimension}d" if dimension in (1, 3) else "minimal_cnn_field")
    request_file = "production_order.json" if dimension in (1, 3) else "production_order.local.json"
    data_file = "grid_supervised.npz" if dimension in (1, 3) else "cnn_grids_minimal.npz"
    request = json.loads((sample / request_file).read_text("utf-8"))
    if dimension == 2:
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        parameters.pop("channels")
        parameters.pop("kernel_size")
        parameters["component_definition"] = designed_parameters(2)["component_definition"]
    request["initialization_policy"] = "fresh"
    request.setdefault("idempotency_key", f"s3-cnn-{dimension}-acceptance")
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    artifact = request["data_bindings"]["cnn.training_data"]
    artifact["uri"] = "s3://test-bucket/data/grids.npz?versionId=v1"
    content = (sample / data_file).read_bytes()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/grids.npz", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"),
               "approved_sources": [{"artifact": artifact, "size_bytes": len(content)}]}
        schema = json.loads((ROOT / "contracts/s3-production-service.schema.json").read_text("utf-8"))
        raw = json.loads(json.dumps(raw))
        jsonschema.Draft202012Validator(schema).validate(raw)
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


@pytest.mark.parametrize("dimension", [None, 1, 2, 3])
def test_cnn_s3_preflight_train_and_explicit_fresh_retrain_keep_pinned_identity(tmp_path, dimension):
    with approved_cnn(tmp_path, dimension=dimension) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and preflight.json()["valid"], preflight.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            root_id, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, root_id)
            assert result["status"] == "succeeded", result
            original_order = api.get(f"/production-orders/{order_id}").json()["order"]
            assert original_order["s3_input_binding"]["source"] == request["data_bindings"]["cnn.training_data"]
            model = api.get(f"/jobs/{root_id}/model")
            assert model.status_code == 200
            onnx.checker.check_model(model.content)
            if dimension is not None:
                card = api.get(f"/jobs/{root_id}/card").json()
                assert card["extra"]["component_definition"] == request["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
            response = api.post(f"/jobs/{root_id}/retrain", json={
                "idempotency_key": "cnn-s3-fresh", "initialization_policy": "fresh"})
            assert response.status_code == 202, response.text
            target = response.json()
            assert target["order_id"] != order_id
            result = terminal(api, target["job_id"])
            assert result["status"] == "succeeded" and not result.get("source_job_id"), result
            fresh = api.get(f"/production-orders/{target['order_id']}").json()["order"]
            assert fresh["s3_input_binding"] == original_order["s3_input_binding"]
            assert fresh["configuration_source"]["job_id"] == root_id
            assert api.get(f"/production-orders/{order_id}").json()["order"] == original_order
        assert request == original


@pytest.mark.parametrize("dimension", [None, 1, 2, 3])
def test_cnn_existing_bounded_acceptance_entry_uses_approved_npz(tmp_path, dimension):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_cnn(tmp_path, dimension=dimension) as (request, config, _, _):
        result = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert result["status"] == "passed" and result["training_epochs"] == 1
        assert result["reopen_idempotency_verified"] and not result["production_approved"]


def test_bounded_cnn_acceptance_requires_explicit_idempotency_before_any_job(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_cnn(tmp_path, dimension=1) as (request, config, _, _):
        request.pop("idempotency_key")
        output = tmp_path / "evidence"
        with pytest.raises(ValueError, match="exact bounded synthetic"):
            verify_production_input(config, request, output, credentials=CREDENTIALS)
        assert not output.exists()


@pytest.mark.parametrize("fault", ["permission", "payload", "version", "metadata", "format",
                                   "conv1d", "conv3d", "custom"])
def test_cnn_s3_unqualified_or_changed_input_is_rejected_without_a_run(tmp_path, fault):
    with approved_cnn(tmp_path) as (request, _, inputs, fixture):
        artifact = request["data_bindings"]["cnn.training_data"]
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"damaged synthetic input")
        elif fault == "version":
            artifact["uri"] = artifact["uri"].replace("v1", "v2")
        elif fault == "metadata":
            artifact["metadata"]["unreviewed"] = True
        elif fault == "format":
            artifact["format"] = "parquet"
        elif fault in {"conv1d", "conv3d"}:
            parameters["spatial_dimension"] = 1 if fault == "conv1d" else 3
        elif fault == "custom":
            parameters["component_definition"] = {}
        before = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert api.get("/production-orders").json()["orders"] == []
            assert api.get("/jobs").json()["jobs"] == []
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("fault", ["valid", "checkpoint", "permission"])
@pytest.mark.parametrize("dimension", [None, 1, 2, 3])
def test_cnn_s3_recorded_failure_requires_strict_resume(tmp_path, fault, dimension):
    with approved_cnn(tmp_path, dimension=dimension) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed", result
        pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1
        if fault == "checkpoint":
            (pointer.parent / manifest["checkpoint_file"]).write_bytes(b"damaged synthetic checkpoint")
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / source).rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "cnn-s3-retry"})
            if fault == "permission":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                if fault == "checkpoint":
                    assert result["status"] == "failed" and "checkpoint_size_mismatch" in result["error"], result
                    assert epochs == []
                else:
                    assert result["status"] == "succeeded", result
                    assert result["summary"]["resumed_from_epoch"] == 1
                    assert result["summary"]["resume_source_job_id"] == source
                    assert epochs == [2]
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (jobs / source).rglob("*") if p.is_file()} == preserved


def test_cnn_s3_shape_mismatch_fails_preflight_and_execution_before_training(tmp_path):
    with approved_cnn(tmp_path) as (request, _, inputs, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["grid_height"] = 7
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = terminal(api, job)
            assert result["status"] == "failed", result
            assert not [e for e in api.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{job}/model").status_code != 200


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("fault", ["digest", "wrong-axis", "mixed-preset", "control", "candidate", "search"])
def test_designed_cnn_s3_rejects_invalid_architecture_and_unqualified_modes(tmp_path, dimension, fault):
    with approved_cnn(tmp_path, dimension=dimension) as (request, _, inputs, _):
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "digest":
            parameters["component_definition"]["architecture"]["blocks"][0]["out_channels"] += 1
        elif fault == "wrong-axis":
            parameters["grid_length" if dimension != 1 else "grid_height"] = 7
        elif fault == "mixed-preset":
            parameters["channels"] = [4, 8]
        elif fault == "control":
            request["training_control"] = {}
        else:
            parameters["incremental" if fault == "candidate" else "hpo"] = {}
        original = json.loads(json.dumps(request))
        preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 422 or (report.status_code == 200 and not report.json()["valid"]), report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (tmp_path / "cache").rglob("*") if p.is_file()} == preserved
        assert request == original
