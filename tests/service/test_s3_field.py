"""Fixed FieldSurrogate S3 inputs through maintainer configuration and HTTP."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import jsonschema
import onnx  # Qualified Windows native import order before app/pandas.
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_field(root, *, invalid_data=None, declare_contract=True):
    sample = ROOT / "sample_data/minimal_field_surrogate"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    artifact = request["data_bindings"]["surrogate.training_data"]
    if not declare_contract:
        artifact["metadata"].pop("contract_id")
    artifact["uri"] = "s3://test-bucket/data/fields.npz?versionId=v1"
    content = (sample / "field_surrogate_training_minimal.npz").read_bytes()
    if invalid_data is not None:
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if invalid_data == "nan":
            arrays["conditions"][0, 0] = np.nan
        elif invalid_data == "coarse-coords":
            arrays["coarse_coords"] = arrays["coarse_coords"][:3]
        elif invalid_data == "missing-array":
            arrays.pop("dense_fields")
        else:
            raise ValueError("unknown synthetic data fault")
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        content = buffer.getvalue()
        artifact["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/fields.npz", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"),
               "approved_sources": [{"artifact": artifact, "size_bytes": len(content)}]}
        raw = json.loads(json.dumps(raw))
        schema = json.loads((ROOT / "contracts/s3-production-service.schema.json").read_text("utf-8"))
        jsonschema.Draft202012Validator(schema).validate(raw)
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_fixed_field_s3_preflight_train_and_fresh_retrain_preserve_source(tmp_path):
    with approved_field(tmp_path) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and preflight.json()["valid"], preflight.text
            assert preflight.json()["submission_ready"], preflight.text
            assert preflight.json()["dataset_validations"][0]["contract_id"] == "temporal-field-surrogate-v1"
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, source)
            assert result["status"] == "succeeded", result
            original_order = api.get(f"/production-orders/{order_id}").json()["order"]
            assert original_order["s3_input_binding"]["source"] == request["data_bindings"]["surrogate.training_data"]
            model = api.get(f"/jobs/{source}/model")
            assert model.status_code == 200
            onnx.checker.check_model(model.content)
            card = api.get(f"/jobs/{source}/card").json()
            assert card["extra"]["internal_components"] == ["PODReducer", "LSTMBlackbox", "RBFLifter"]
            response = api.post(f"/jobs/{source}/retrain", json={
                "idempotency_key": "field-s3-fresh", "initialization_policy": "fresh"})
            assert response.status_code == 202, response.text
            target = response.json()
            assert target["order_id"] != order_id
            result = terminal(api, target["job_id"])
            assert result["status"] == "succeeded" and not result.get("source_job_id"), result
            fresh = api.get(f"/production-orders/{target['order_id']}").json()["order"]
            assert fresh["s3_input_binding"] == original_order["s3_input_binding"]
            assert fresh["configuration_source"]["job_id"] == source
            assert api.get(f"/production-orders/{order_id}").json()["order"] == original_order
        assert request == original


def test_fixed_field_bounded_acceptance_uses_original_npz(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_field(tmp_path) as (request, config, _, _):
        result = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert result["status"] == "passed" and result["reopen_idempotency_verified"]
        assert result["component"] == "FieldSurrogate" and not result["production_approved"]


@pytest.mark.parametrize("fault", ["permission", "payload", "version", "metadata", "format", "candidate", "custom"])
def test_fixed_field_s3_unapproved_or_changed_source_cannot_create_run(tmp_path, fault):
    with approved_field(tmp_path) as (request, _, inputs, fixture):
        artifact = request["data_bindings"]["surrogate.training_data"]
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
        else:
            request["recipe_snapshot"]["nodes"][0]["parameters"][
                "incremental" if fault == "candidate" else "component_definition"] = {}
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
def test_fixed_field_s3_strict_retry_after_recorded_node_exit(tmp_path, fault):
    with approved_field(tmp_path) as (request, _, inputs, fixture):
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
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "field-s3-retry"})
            if fault == "permission":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                if fault == "checkpoint":
                    assert result["status"] == "failed" and "FieldSurrogate resume rejected" in result["error"], result
                    assert epochs == []
                else:
                    assert result["status"] == "succeeded", result
                    assert result["summary"]["resumed_from_epoch"] == 1
                    assert result["summary"]["resume_source_job_id"] == source
                    assert epochs == [2]
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (jobs / source).rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["nan", "coarse-coords", "missing-array", "window"])
def test_fixed_field_s3_valid_object_identity_does_not_bypass_data_semantics(tmp_path, fault):
    with approved_field(tmp_path, invalid_data=None if fault == "window" else fault) as (request, _, inputs, _):
        if fault == "window":
            request["recipe_snapshot"]["nodes"][0]["parameters"]["seq_len"] = 3
        preserved = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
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
            else:
                assert api.get("/jobs").json()["jobs"] == []
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == preserved


def test_fixed_field_missing_contract_is_unverified_not_submission_ready(tmp_path):
    with approved_field(tmp_path, declare_contract=False) as (request, _, inputs, _):
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200, report.text
            assert not report.json()["submission_ready"]
            assert any(item["code"] == "DATASET_PREFLIGHT_NOT_APPLICABLE"
                       for item in report.json()["warning_items"])
            assert api.get("/jobs").json()["jobs"] == []
