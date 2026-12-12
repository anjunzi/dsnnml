"""DMD's own S3 snapshot contract at production/bundle/retrain boundaries."""

import hashlib
import io
import json
import zipfile
from contextlib import contextmanager

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_reduction import ROOT, approved_pod


@contextmanager
def approved_dmd(root, **kwargs):
    with approved_pod(root, **kwargs) as (request, config, inputs, fixture):
        sample = json.loads((ROOT / "sample_data/minimal_reduction_rom/production_order.dmd.local.json").read_text("utf-8"))
        request["recipe_snapshot"] = sample["recipe_snapshot"]
        request["idempotency_key"] = "s3-dmd-synthetic"
        yield request, config, inputs, fixture


def test_dmd_s3_preflight_fit_bundle_fresh_and_reopen(tmp_path):
    with approved_dmd(tmp_path) as (request, _, inputs, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert preview.json()["dataset_validations"][0]["contract_id"] == "field-snapshots-v1"
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "succeeded", result
            assert result["summary"]["train_snapshots"] == 9
            assert result["summary"]["holdout_snapshots"] == 3
            bundle = api.get(f"/jobs/{source}/bundle")
            assert bundle.status_code == 200
            with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["component"] == "DMDReducer"
                assert set(archive.namelist()) == {"manifest.json", "reducer.pt", "report.json"}
                for name, identity in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
                report = json.loads(archive.read("report.json"))
                assert report["parameters"]["dt"] == 0.1
                assert len(report["fit_report"]["frequencies"]) == 2
                assert len(report["fit_report"]["growth_rates"]) == 2
            card = api.get(f"/jobs/{source}/card").json()
            assert card["training"]["mode"] == "offline_fit"
            body = {"idempotency_key": "dmd-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{source}/retrain", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            fresh = terminal(api, target)
            assert fresh["status"] == "succeeded" and not fresh.get("source_job_id"), fresh
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["reducer.snapshots"]
            assert order["configuration_source"]["job_id"] == source
            assert api.post(f"/jobs/{source}/retrain", json=body).json()["job_id"] == target
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202 and response.json()["idempotent_replay"]
            assert response.json()["job_id"] == source


def test_dmd_s3_retry_refuses_without_complete_stage(tmp_path, monkeypatch):
    with approved_dmd(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        next((tmp_path / "jobs" / source / "stages").glob("*.json")).unlink()  # Owned synthetic fixture only.
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}
        body = {"idempotency_key": "dmd-retry-must-not-fit"}
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and not preview.json()["eligible"]
        rejected = api.post(f"/jobs/{source}/retry", json=body)
        assert rejected.status_code == 409 and "DMD" in rejected.text and "fresh" in rejected.text
        assert len(api.get("/jobs").json()["jobs"]) == 1
        response = api.post(f"/jobs/{source}/retrain", json={
            "idempotency_key": "dmd-failure-fresh", "initialization_policy": "fresh"})
        assert response.status_code == 202, response.text
        assert terminal(api, response.json()["job_id"])["status"] == "succeeded"
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["permission", "cache", "version", "metadata", "port", "onnx", "contract", "candidate", "search", "definition"])
def test_dmd_s3_unapproved_inputs_and_modes_are_rejected(tmp_path, fault):
    with approved_dmd(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["reducer.snapshots"]
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "cache":
            next((tmp_path / "cache").rglob("*.parquet")).write_bytes(b"owned synthetic corruption")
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
        else:
            parameters[{"candidate": "incremental", "search": "hpo", "definition": "component_definition"}[fault]] = {}
        before = {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["valid"], preview.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert before == {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["nan", "short", "text"])
def test_dmd_bad_snapshots_cannot_deliver(tmp_path, fault):
    with approved_dmd(tmp_path, invalid_data=fault) as (request, _, inputs, _):
        if fault == "text":
            request["recipe_snapshot"]["nodes"][0]["parameters"]["columns"] = ["field_0"]
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                job = response.json()["job_id"]
                assert terminal(api, job)["status"] == "failed"
                assert api.get(f"/jobs/{job}/bundle").status_code == 409


def test_dmd_bounded_acceptance_does_not_invent_epochs(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_dmd(tmp_path) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "evidence",
                                         credentials={"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"})
        assert report["status"] == "passed" and report["execution_mode"] == "offline_fit"
        assert "training_epochs" not in report and report["bundle_sha256"]
