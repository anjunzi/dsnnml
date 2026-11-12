"""Minimal actual CPU recovery through JobManager and public HTTP admission."""

import hashlib
import json
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import cnn_control_dispatch as dispatch
from dsnnml.service.app import create_app
from dsnnml.service.cnn_control import execute_qualified_cnn_control
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_control_config import configured
from tests.service.test_cnn_control_numerical import _fail_after_second_epoch


def wait(manager, identifier):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        info = manager.get(identifier)
        if info["status"] not in ("pending", "running", "canceling"):
            return info
        time.sleep(.05)
    pytest.fail("minimal controlled recovery did not reach a terminal state")


def minimal_order(tmp_path, monkeypatch):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    order["name"] = "minimal controlled lifecycle"
    arrays = {}
    for split in ("train", "validation", "test"):
        grid = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4) / 24
        arrays[split + "_grids"] = grid
        arrays[split + "_targets"] = grid.mean(axis=(2, 3))
    dataset = tmp_path / "tiny.npz"
    np.savez_compressed(dataset, **arrays)
    order["data_bindings"] = {"cnn.training_data": ArtifactRef.from_local_file(
        "tiny", dataset, kind="dataset", format="npz").to_dict()}
    return order, config


@pytest.mark.skipif(os.name != "nt", reason="Windows owned control execution and recovery receipts")
@pytest.mark.parametrize("entry,queue_rejected", [("manager", False), ("manager", True), ("http", False)])
def test_manager_recovery_terminal_and_durable_replay(tmp_path, monkeypatch, entry, queue_rejected):
    order, config = minimal_order(tmp_path, monkeypatch)
    client = None
    if entry == "http":
        app = create_app(jobs_dir=tmp_path / "jobs", cnn_control_config=config)
        client = TestClient(app)
        manager = app.state.manager
    else:
        manager = JobManager(tmp_path / "jobs", cnn_control_config=config)
    try:
        monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _fail_after_second_epoch)
        root, _, _ = manager.submit_production_order(order=order)
        origin = root["job_id"]
        failed = wait(manager, origin)
        assert failed["status"] == "failed" and "injected failure" in failed["error"]
        monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", execute_qualified_cnn_control)
        if queue_rejected:
            before = manager._orders.get_run(origin)[FIELD]
            original_submit = manager._pool.submit
            def fail_submit(*args, **kwargs):
                raise RuntimeError("injected queue rejection")
            monkeypatch.setattr(manager._pool, "submit", fail_submit)
            with pytest.raises(RuntimeError, match="injected queue rejection"):
                manager._retry_controlled_cnn(origin, idempotency_key="recovery-one")
            identifier = "retry-" + hashlib.sha256((origin + "\0recovery-one").encode()).hexdigest()[:20]
            rejected = manager._orders.get_run(identifier)
            assert rejected["status"] == "failed" and "Run dispatch failed" in rejected["error"]
            assert rejected["cnn_control_recovery"]["dispatch_authorized"] is False
            assert rejected["cnn_control_dispatch_gate"]["state"] == "closed_unreserved"
            assert manager._orders.get_run(origin)[FIELD] == before
            replay, replayed = manager._retry_controlled_cnn(origin, idempotency_key="recovery-one")
            assert replayed and replay["job_id"] == identifier and replay["status"] == "failed"
            assert manager._orders.get_run(origin)[FIELD] == before
            count = len(manager._orders.list_runs())
            report = manager.validate_retry(origin, idempotency_key="other-branch")
            assert report["eligible"], report
            assert len(manager._orders.list_runs()) == count
            assert manager._orders.get_run(origin)[FIELD] == before
            monkeypatch.setattr(manager._pool, "submit", original_submit)
            replacement, replayed = manager.retry(origin, idempotency_key="other-branch")
            assert not replayed
            completed = wait(manager, replacement["job_id"])
            assert completed["status"] == "succeeded", completed
            assert completed["summary"]["resumed_from_epoch"] == 2
            ledger = manager._orders.get_run(origin)[FIELD]
            assert len(ledger["operations"]) == 2 and ledger["active"] is None
            assert all(op["attempt_run_id"] != identifier for op in ledger["operations"].values())
            return
        if client is not None:
            from pathlib import Path
            qualification = Path(config.qualifications_path)
            original = qualification.read_bytes()
            before = manager._orders.get_run(origin)[FIELD]
            count = len(manager._orders.list_runs())
            body = {"idempotency_key": "recovery-one"}
            missing_key = client.post(f"/jobs/{origin}/retry", json={})
            assert missing_key.status_code == 409 and "CNN_CONTROL_RECOVERY_NOT_READY" in missing_key.text
            report = client.post(f"/jobs/{origin}/retry/validate", json=body)
            assert report.status_code == 200 and report.json()["eligible"], report.text
            assert "checkpoint_numerical_state" in report.json()["checked"]
            assert "execution_recheck" in report.json()["pending_checks"]
            revoked = json.loads(original)
            revoked["policies"][0]["status"] = "revoked"
            qualification.write_text(json.dumps(revoked))
            denied = client.post(f"/jobs/{origin}/retry", json=body)
            assert denied.status_code == 409 and "CNN_CONTROL_RECOVERY_NOT_READY" in denied.text
            invalid = client.post(f"/jobs/{origin}/retry/validate", json=body)
            assert invalid.status_code == 200 and not invalid.json()["eligible"]
            assert len(manager._orders.list_runs()) == count
            assert manager._orders.get_run(origin)[FIELD] == before
            qualification.write_bytes(original)
            accepted = client.post(f"/jobs/{origin}/retry", json=body)
            assert accepted.status_code == 202, accepted.text
            child, replayed = accepted.json(), accepted.json()["idempotent_replay"]
        else:
            child, replayed = manager._retry_controlled_cnn(origin, idempotency_key="recovery-one")
        assert not replayed and child["source_job_id"] == origin
        completed = wait(manager, child["job_id"])
        assert completed["status"] == "succeeded", completed
        assert completed["summary"]["resumed_from_epoch"] == 2
        ledger = manager._orders.get_run(origin)[FIELD]
        assert ledger["active"] is None and len(ledger["operations"]) == 2
        replay, replayed = manager._retry_controlled_cnn(origin, idempotency_key="recovery-one")
        assert replayed and replay["status"] == "succeeded"
        assert replay["job_id"] == child["job_id"]
        assert manager._orders.get_run(origin)[FIELD] == ledger
        if client is not None:
            response = client.post(f"/jobs/{origin}/retry", json={"idempotency_key": "recovery-one"})
            assert response.status_code == 202 and response.json()["idempotent_replay"]
            conflict = client.post(f"/jobs/{origin}/retry", json={"idempotency_key": "recovery-one", "reason": "changed"})
            assert conflict.status_code == 409 and "JOB_RETRY_CONFLICT" in conflict.text
            report = client.post(f"/jobs/{origin}/retry/validate", json={"idempotency_key": "recovery-one"})
            assert report.json()["idempotent_replay"] and report.json()["existing_job_id"] == child["job_id"]
            assert client.get("/capabilities/cnn-training-control").json()["retry_supported"] is True
            assert manager._orders.get_run(origin)[FIELD] == ledger
        with pytest.raises(OrderConflictError):
            manager._retry_controlled_cnn(origin, idempotency_key="recovery-one", reason="different")
        # A replay after restart is an observation, never a second enqueue.
        second = JobManager(manager.jobs_dir, cnn_control_config=config)
        try:
            monkeypatch.setattr(second, "_enqueue_run", lambda *a, **kw: pytest.fail("replay re-enqueued"))
            replay, replayed = second._retry_controlled_cnn(origin, idempotency_key="recovery-one")
            assert replayed and replay["status"] == "succeeded"
        finally:
            second.shutdown(wait=True)
        assert manager._orders.get_run(origin)[FIELD] == ledger
    finally:
        if client is not None:
            client.close()
        manager.shutdown(wait=True)
