"""S3 retries reuse real recorded node-stop authority and strict LSTM checkpoints."""

import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from tests.service.s3_recovery_support import epoch_exit_registry as _registry
from tests.service.test_s3_production_inputs import ROOT, approved_input, terminal


@pytest.mark.parametrize("fault", ["valid", "permission", "payload", "disabled", "stop-proof", "checkpoint"])
def test_s3_retry_restores_committed_epoch_after_recorded_node_exit(tmp_path, fault):
    with approved_input(tmp_path) as (request, config, fixture, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed", result
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.parquet")).write_bytes(b"damaged test data")
        elif fault == "disabled":
            config = None
        elif fault == "stop-proof":
            # Remove evidence only in this synthetic database; never fabricate it.
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                run = json.loads(connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source,)).fetchone()[0])
                run.pop("ordinary_launch_authority", None)
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), source))
        elif fault == "checkpoint":
            pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
            manifest = json.loads(pointer.read_text("utf-8"))
            (pointer.parent / manifest["checkpoint_file"]).write_bytes(b"damaged test checkpoint")
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / source).rglob("*") if p.is_file()}
        try:
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=config)) as api:
                body = {"idempotency_key": "s3-recorded-retry"}
                response = api.post(f"/jobs/{source}/retry", json=body)
                if fault not in {"valid", "checkpoint"}:
                    assert response.status_code in (409, 422), response.text
                    assert len(api.get("/jobs").json()["jobs"]) == 1
                    return
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                if fault == "checkpoint":
                    assert result["status"] == "failed" and "required resume rejected" in result["error"], result
                    assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                    return
                assert result["status"] == "succeeded", result
                assert result["summary"]["resumed_from_epoch"] == 1
                assert result["summary"]["resume_source_job_id"] == source
                epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert epochs == [2]
                assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
        finally:
            # Check after service shutdown too, including every early rejection.
            assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (jobs / source).rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["valid", "ancestor-stop-proof", "permission"])
def test_s3_multiple_recorded_failures_resume_only_remaining_epoch(tmp_path, fault):
    with approved_input(tmp_path) as (request, config, fixture, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
        jobs, source, root, order_id = tmp_path / "jobs", None, None, None
        preserved = {}
        for epoch in (1, 2):
            backends = NodeExecutionBackendRegistry()
            backends.register(NodeProcessExecutionBackend(partial(_registry, epoch=epoch)))
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=config,
                    runner=DefaultJobRunner(execution_backends=backends))) as api:
                response = (api.post("/production-orders", json=request) if source is None else
                            api.post(f"/jobs/{source}/retry", json={"idempotency_key": "generation-2"}))
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                result = terminal(api, source)
                assert result["status"] == "failed", result
                root = root or source
                order_id = order_id or result["order_id"]
                assert result["root_job_id"] == root and result["attempt"] == epoch
                pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
                assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == epoch
            preserved.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (jobs / source).rglob("*") if p.is_file()})
        if fault == "ancestor-stop-proof":
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                run = json.loads(connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (root,)).fetchone()[0])
                run.pop("ordinary_launch_authority", None)
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), root))
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "generation-3"})
            if fault != "valid":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 2
                assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in preserved.items())
                return
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            assert result["root_job_id"] == root and result["attempt"] == 3
            assert result["summary"]["resumed_from_epoch"] == 2
            assert result["summary"]["resume_source_job_id"] == source
            epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            assert epochs == [3]
            order = api.get(f"/production-orders/{order_id}").json()
            assert len(order["jobs"]) == 3
            assert order["order"]["s3_input_binding"]["source"] == request["data_bindings"]["network.training_data"]
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in preserved.items())


@pytest.mark.parametrize("fault", ["permission", "payload"])
def test_queued_s3_retry_revalidates_before_entering_runner(tmp_path, fault):
    with approved_input(tmp_path) as (request, config, fixture, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        jobs = tmp_path / "jobs"
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert terminal(api, source)["status"] == "failed"
        preserved = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / source).rglob("*") if p.is_file()}
        entered, release = threading.Event(), threading.Event()
        calls = []

        def queue_blocker(context):
            calls.append(context.job_id)
            entered.set()
            assert release.wait(15), "owned queue fixture was not released"
            return {}

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config, runner=queue_blocker)) as api:
            try:
                local = json.loads(json.dumps(request))
                local["idempotency_key"] = "local-queue-blocker"
                local["data_bindings"]["network.training_data"]["uri"] = (
                    ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet").as_uri()
                blocker = api.post("/production-orders", json=local)
                assert blocker.status_code == 202, blocker.text
                assert entered.wait(10)
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued-recovery"})
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                assert api.get(f"/jobs/{target}").json()["status"] == "pending"
                if fault == "permission":
                    fixture.deny_prefix = "data/"
                else:
                    next((tmp_path / "cache").rglob("payload.parquet")).write_bytes(b"changed while queued")
            finally:
                release.set()
            result = terminal(api, target)
            assert result["status"] == "failed", result
            assert calls == [blocker.json()["job_id"]], "recovery entered computation after source invalidation"
            assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in preserved.items())
