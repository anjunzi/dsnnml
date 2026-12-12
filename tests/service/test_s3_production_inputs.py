"""Approved S3 references through the existing production HTTP interface."""

import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

import onnx  # Qualified Windows native import order, before app/pandas.
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.s3_recovery_support import terminal
from tests.service.test_s3_https_transport import connect

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def approved_input(tmp_path, *, prepare=True):
    sample = ROOT / "sample_data/minimal_lstm_blackbox"
    request = json.loads((sample / "production_order.local.json").read_text(encoding="utf-8"))
    data = (sample / "lstm_training_minimal.parquet").read_bytes()
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    request["data_bindings"]["network.training_data"]["uri"] = "s3://test-bucket/data/input.parquet?versionId=v1"
    source = ArtifactRef.from_value(request["data_bindings"]["network.training_data"])
    with s3_https_fixture(tmp_path) as fixture, connect(fixture, max_object_bytes=65536) as store:
        fixture.seed("data/input.parquet", data, "v1")
        materializer = S3DatasetMaterializer(tmp_path / "cache", store=store)
        if prepare:
            materializer.materialize(source, size_bytes=len(data))
        config = S3ProductionInputs(materializer, approved_sources=[(source, len(data))])
        yield request, config, fixture, materializer


def test_s3_source_and_local_mapping_are_bound_to_order_and_run_across_restart(tmp_path):
    with approved_input(tmp_path) as (request, config, _, _):
        original = json.loads(json.dumps(request))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config)) as api:
            before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200, preflight.text
            assert preflight.json()["valid"], preflight.text
            assert api.get("/production-orders").json()["orders"] == []
            assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == before
            submitted = api.post("/production-orders", json=request)
            assert submitted.status_code == 202, submitted.text
            job_id, order_id = submitted.json()["job_id"], submitted.json()["order_id"]
            assert terminal(api, job_id)["status"] == "succeeded"
            stored = api.get(f"/production-orders/{order_id}").json()
            assert stored["job"]["job_id"] == job_id
            order = stored["order"]
            assert order["s3_input_binding"]["source"] == original["data_bindings"]["network.training_data"]
            assert order["data_bindings"]["network.training_data"]["uri"].startswith("file:")
            assert order["s3_input_binding"]["local"] == order["data_bindings"]["network.training_data"]
            model = api.get(f"/jobs/{job_id}/model")
            assert model.status_code == 200
            onnx.checker.check_model(model.content)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202, replay.text
            assert replay.json()["job_id"] == job_id and replay.json()["idempotent_replay"]
            assert api.get(f"/production-orders/{order_id}").json()["order"] == order
        assert request == original


@pytest.mark.parametrize("failure", ["disabled", "unprepared", "unapproved", "tampered", "denied", "version-gone"])
def test_invalid_source_or_cache_cannot_create_an_order_or_run(tmp_path, failure):
    with approved_input(tmp_path, prepare=failure != "unprepared") as (request, config, fixture, materializer):
        if failure == "disabled":
            config = None
        elif failure == "unapproved":
            config = S3ProductionInputs(materializer, approved_sources=[])
        elif failure == "tampered":
            next((tmp_path / "cache").rglob("payload.parquet")).write_bytes(b"corrupt")
        elif failure == "denied":
            fixture.deny_prefix = "data/"
        elif failure == "version-gone":
            del fixture.objects[("data/input.parquet", "v1")]
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=config)) as api:
            before = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"]
            assert report.json()["error_items"][0]["code"] == "S3_INPUT_NOT_READY"
            submitted = api.post("/production-orders", json=request)
            assert submitted.status_code == 422, submitted.text
            assert api.get("/production-orders").json()["orders"] == []
            assert api.get("/jobs").json()["jobs"] == []
            assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("change", ["metadata", "version", "runtime_policy", "injected_binding", "local_cache_uri"])
def test_request_cannot_change_approved_identity_or_launder_private_copy(tmp_path, change):
    with approved_input(tmp_path) as (request, config, _, _):
        artifact = request["data_bindings"]["network.training_data"]
        if change == "metadata":
            artifact["metadata"]["unreviewed"] = True
        elif change == "version":
            artifact["version"] = "unreviewed"
        elif change == "runtime_policy":
            request["initialization_policy"] = "runtime_policy"
        elif change == "injected_binding":
            request["s3_input_binding"] = {"contract": "s3-production-input-binding-v1"}
        else:
            artifact["uri"] = next((tmp_path / "cache").rglob("payload.parquet")).as_uri()
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=config)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert api.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("fault", ["permission", "payload", "mapping", "order"])
def test_change_while_queued_refuses_execution_retry_and_retrain(tmp_path, fault):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def runner(context):
        calls.append(context.job_id)
        entered.set()
        assert release.wait(15)
        return {}

    with approved_input(tmp_path) as (request, config, fixture, _):
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner, s3_inputs=config)) as api:
            try:
                local = json.loads(json.dumps(request))
                local["data_bindings"]["network.training_data"]["uri"] = (
                    ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet").as_uri()
                local["idempotency_key"] = "queue-blocker-local"
                first = api.post("/production-orders", json=local)
                assert first.status_code == 202, first.text
                assert entered.wait(10)
                second = api.post("/production-orders", json=request)
                assert second.status_code == 202, second.text
                job = second.json()["job_id"]
                if fault == "permission":
                    fixture.deny_prefix = "data/"
                elif fault == "payload":
                    next((tmp_path / "cache").rglob("payload.parquet")).write_bytes(b"corrupt")
                elif fault == "mapping":
                    next((tmp_path / "cache").rglob("mapping.json")).unlink()
                else:
                    with sqlite3.connect(tmp_path / "jobs/control_plane.sqlite3") as connection:
                        row = connection.execute("SELECT order_json FROM production_orders WHERE order_id=?",
                                                 (second.json()["order_id"],)).fetchone()
                        changed = json.loads(row[0])
                        changed["name"] = "tampered queued order"
                        connection.execute("UPDATE production_orders SET order_json=? WHERE order_id=?",
                                           (json.dumps(changed), second.json()["order_id"]))
            finally:
                release.set()
            assert terminal(api, job)["status"] == "failed"
            assert calls == [first.json()["job_id"]]
            assert api.post(f"/jobs/{job}/retry", json={"idempotency_key": "closed-retry"}).status_code in (409, 422)
            assert api.post(f"/jobs/{job}/retrain", json={"idempotency_key": "closed-retrain"}).status_code == 422
            stored = api.get(f"/production-orders/{second.json()['order_id']}").json()
            assert stored["order"]["s3_input_binding"]["source"] == request["data_bindings"]["network.training_data"]
            assert len(stored["jobs"]) == 1


def test_relocation_is_not_a_new_logical_order_or_silent_binding_rewrite(tmp_path):
    with approved_input(tmp_path) as (request, config, _, materializer):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, runner=lambda ctx: {}, s3_inputs=config)) as api:
            first = api.post("/production-orders", json=request).json()
            assert terminal(api, first["job_id"])["status"] == "succeeded"
            original_order = api.get(f"/production-orders/{first['order_id']}").json()["order"]
        source = ArtifactRef.from_value(request["data_bindings"]["network.training_data"])
        size = next((tmp_path / "cache").rglob("payload.parquet")).stat().st_size
        relocated = S3DatasetMaterializer(tmp_path / "other-cache", store=materializer.store)
        relocated.materialize(source, size_bytes=size)
        new_config = S3ProductionInputs(relocated, approved_sources=[(source, size)])
        with TestClient(create_app(jobs_dir=jobs, runner=lambda ctx: {}, s3_inputs=new_config)) as api:
            # Logical identity is the same, so this is NOT a 409 request conflict.
            # But stored placement cannot be silently rewritten or reused under
            # a different root: recheck of the original binding must refuse.
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert response.json()["error"]["code"] == "S3_INPUT_NOT_READY"
            assert api.get(f"/production-orders/{first['order_id']}").json()["order"] == original_order
            assert len(api.get("/jobs").json()["jobs"]) == 1


def test_failed_run_insert_rolls_back_complete_source_order_transaction(tmp_path):
    with approved_input(tmp_path) as (request, config, _, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config), raise_server_exceptions=False) as api:
            # Fault at the external SQLite storage boundary, only in this test DB.
            connection = sqlite3.connect(jobs / "control_plane.sqlite3")
            try:
                connection.execute("CREATE TRIGGER refuse_test_run BEFORE INSERT ON training_runs "
                                   "BEGIN SELECT RAISE(ABORT, 'synthetic transaction failure'); END")
                connection.commit()
            finally:
                connection.close()
            response = api.post("/production-orders", json=request)
            assert response.status_code == 500
            assert api.get("/production-orders").json()["orders"] == []
            assert api.get("/jobs").json()["jobs"] == []
            assert next((tmp_path / "cache").rglob("payload.parquet")).is_file()


def test_new_approved_object_version_conflicts_with_existing_idempotency_key(tmp_path):
    with approved_input(tmp_path) as (request, _, fixture, materializer):
        original = ArtifactRef.from_value(request["data_bindings"]["network.training_data"])
        changed = json.loads(json.dumps(request))
        changed["data_bindings"]["network.training_data"]["uri"] = original.uri.replace("v1", "v2")
        next_source = ArtifactRef.from_value(changed["data_bindings"]["network.training_data"])
        data = fixture.objects[("data/input.parquet", "v1")]
        fixture.seed("data/input.parquet", data, "v2")
        materializer.materialize(next_source, size_bytes=len(data))
        config = S3ProductionInputs(materializer, approved_sources=[(original, len(data)), (next_source, len(data))])
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {}, s3_inputs=config)) as api:
            first = api.post("/production-orders", json=request)
            assert first.status_code == 202
            assert terminal(api, first.json()["job_id"])["status"] == "succeeded"
            conflict = api.post("/production-orders", json=changed)
            assert conflict.status_code == 409, conflict.text
            assert len(api.get("/production-orders").json()["orders"]) == 1
