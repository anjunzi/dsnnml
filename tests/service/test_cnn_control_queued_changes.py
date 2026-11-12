"""Real executor queue + HTTP cancellation/revocation; tiny CPU source/resume."""

import hashlib
import json
import os
from pathlib import Path
from threading import Event

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import cnn_control_dispatch as dispatch
from dsnnml.service.app import create_app
from dsnnml.service.cnn_control import execute_qualified_cnn_control
from dsnnml.service.cnn_control_budget import FIELD
from tests.service.test_cnn_control_lifecycle import minimal_order, wait
from tests.service.test_cnn_control_numerical import _fail_after_second_epoch


@pytest.mark.parametrize("change", ["cancel", "revoke"])
@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned control training and recovery")
def test_queued_recovery_change_never_reserves_and_original_source_remains_usable(tmp_path, monkeypatch, change):
    order, config = minimal_order(tmp_path, monkeypatch)
    app = create_app(jobs_dir=tmp_path / "jobs", cnn_control_config=config)
    manager = app.state.manager
    entered, release = Event(), Event()
    blocker = None
    try:
        with TestClient(app) as client:
            monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _fail_after_second_epoch)
            response = client.post("/production-orders", json=order)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = wait(manager, root)
            assert failed["status"] == "failed" and "injected failure" in failed["error"]
            monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", execute_qualified_cnn_control)
            before = manager._orders.get_run(root)[FIELD]
            files = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (manager.jobs_dir / root / "checkpoints/in_progress").iterdir()}
            assert files
            def hold_worker():
                entered.set()
                if not release.wait(timeout=60):
                    raise AssertionError("test queue barrier was not released")
            blocker = manager._pool.submit(hold_worker)
            assert entered.wait(timeout=5)
            response = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "queued"})
            assert response.status_code == 202 and response.json()["status"] == "pending", response.text
            child = response.json()["job_id"]
            assert manager._orders.get_run(child)["cnn_control_dispatch_gate"]["state"] == "pending"
            qualification = Path(config.qualifications_path)
            original = qualification.read_bytes()
            if change == "cancel":
                canceled = client.post(f"/jobs/{child}/cancel", json={"reason": "queued acceptance cancellation"})
                assert canceled.status_code in (200, 202), canceled.text
                assert wait(manager, child)["status"] == "canceled"
            else:
                revoked = json.loads(original)
                revoked["policies"][0]["status"] = "revoked"
                qualification.write_text(json.dumps(revoked))
            release.set()
            blocker.result(timeout=5)
            terminal = wait(manager, child)
            assert terminal["status"] == ("canceled" if change == "cancel" else "failed"), terminal
            assert manager._orders.get_run(child)["cnn_control_dispatch_gate"]["state"] == "closed_unreserved"
            assert manager._orders.get_run(root)[FIELD] == before
            assert not manager.model_path(child).exists()
            if change == "revoke":
                assert "qualification_revoked" in terminal["error"], terminal
                qualification.write_bytes(original)
            replay = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "queued"})
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == child
            response = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "after-closed"})
            assert response.status_code == 202, response.text
            replacement = response.json()["job_id"]
            completed = wait(manager, replacement)
            assert completed["status"] == "succeeded" and completed["summary"]["resumed_from_epoch"] == 2, completed
            onnx.checker.check_model(onnx.load(str(manager.model_path(replacement))))
            ledger = manager._orders.get_run(root)[FIELD]
            assert ledger["active"] is None and len(ledger["operations"]) == 2
            assert all(op["attempt_run_id"] != child for op in ledger["operations"].values())
            assert ledger["binding"] == before["binding"]
            assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in files.items())
    finally:
        release.set()
        if blocker is not None:
            blocker.result(timeout=5)
        manager.shutdown(wait=True)
