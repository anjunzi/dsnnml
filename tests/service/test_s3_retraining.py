"""S3 explicit fresh retraining retains remote identity, not cache-path authority."""

import hashlib

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import approved_input, terminal


def test_s3_explicit_retrain_preserves_source_and_creates_independent_run(tmp_path):
    with approved_input(tmp_path) as (request, config, _, _):
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=config)) as api:
            first = api.post("/production-orders", json=request)
            assert first.status_code == 202, first.text
            parent = first.json()["job_id"]
            assert terminal(api, parent)["status"] == "succeeded"
            old = api.get(f"/production-orders/{first.json()['order_id']}").json()["order"]
            body = {"idempotency_key": "explicit-s3-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{parent}/retrain", json=body)
            assert response.status_code == 202, response.text
            new = response.json()
            assert new["job_id"] != parent and new["order_id"] != first.json()["order_id"]
            result = terminal(api, new["job_id"])
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{new['order_id']}").json()["order"]
            assert order["s3_input_binding"] == old["s3_input_binding"]
            assert order["configuration_source"]["job_id"] == parent
            assert order["initialization_policy"] == "fresh"
            assert not result.get("source_job_id")
            replay = api.post(f"/jobs/{parent}/retrain", json=body)
            assert replay.status_code == 202 and replay.json()["job_id"] == new["job_id"]
            assert api.get(f"/production-orders/{first.json()['order_id']}").json()["order"] == old


@pytest.mark.parametrize("fault", ["permission", "payload", "mapping", "disabled", "replacement"])
def test_s3_retrain_refuses_unavailable_source_without_new_order(tmp_path, fault):
    with approved_input(tmp_path) as (request, config, fixture, _):
        jobs = tmp_path / "jobs"
        # This admission-only fixture performs no numerical training.
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config, runner=lambda ctx: {})) as api:
            first = api.post("/production-orders", json=request)
            assert first.status_code == 202, first.text
            parent = first.json()["job_id"]
            assert terminal(api, parent)["status"] == "succeeded"
        body = {"idempotency_key": "rejected-fresh", "initialization_policy": "fresh"}
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.parquet")).write_bytes(b"corrupt synthetic input")
        elif fault == "mapping":
            next((tmp_path / "cache").rglob("mapping.json")).write_text("{}", encoding="utf-8")
        elif fault == "disabled":
            config = None
        else:
            body["data_bindings"] = request["data_bindings"]
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config, runner=lambda ctx: {})) as api:
            response = api.post(f"/jobs/{parent}/retrain", json=body)
            assert response.status_code == 422, response.text
            assert len(api.get("/production-orders").json()["orders"]) == 1
            assert len(api.get("/jobs").json()["jobs"]) == 1
        assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (tmp_path / "cache").rglob("*") if p.is_file()} == before
