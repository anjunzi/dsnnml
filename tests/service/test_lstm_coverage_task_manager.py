"""Owned LSTM source through shared task state and actual numerical worker."""

from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import lstm_coverage_task_manager as module
from dsnnml.service.app import create_app
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


def test_actual_source_task_replay_cancel_and_reopen(tmp_path, monkeypatch):
    training, artifact = training_request(tmp_path, "preset")
    app = create_app(jobs_dir=tmp_path / "jobs")
    root = tmp_path / "coverage_tasks"
    with TestClient(app) as client:
        job, _ = _submit(client, training)
        args = dict(dataset_sha256=artifact["checksum"][7:], split="train", columns=[0],
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
        manager = module.LSTMCoverageTaskManager(app.state.manager, root)
        release = Event()
        try:
            with pytest.raises(OSError):
                module.LSTMCoverageTaskManager(app.state.manager, root)
            task, replay = manager.submit(job, args, "once")
            assert not replay
            manager._futures[task["task_id"]].result(timeout=40)
            done = manager.get(task["task_id"])
            assert done["status"] == "succeeded", done
            report = manager.reports.get(done["report_id"])
            assert report["run_binding"]["job_id"] == job
            assert report["window_dataset_binding_verified"]
            ready = Event()

            def blocked(*args, **kwargs):
                ready.set()
                assert release.wait(5)
                kwargs["check_cancelled"]()
                pytest.fail("cancellation ignored")

            with monkeypatch.context() as patch:
                patch.setattr(module, "evaluate_lstm_run_coverage", blocked)
                running, _ = manager.submit(job, args, "cancel-running")
                assert ready.wait(5)
                pending, _ = manager.submit(job, args, "cancel-pending")
                assert manager.cancel(pending["task_id"])["status"] == "canceled"
                assert manager.cancel(running["task_id"])["status"] == "canceling"
                release.set()
                for record in (running, pending):
                    manager._futures[record["task_id"]].result(timeout=10)
                    result = manager.get(record["task_id"])
                    assert result["status"] == "canceled" and result["report_id"] is None
            assert len(list(manager.reports.root.glob("*.json"))) == 1
            assert len(client.get("/jobs").json()["jobs"]) == 1
        finally:
            release.set()
            manager.shutdown()
        # Saved-task replay needs no surviving source file and starts no worker.
        (tmp_path / "windows.parquet").unlink()
        reopened = module.LSTMCoverageTaskManager(app.state.manager, root)
        try:
            record, replay = reopened.submit(job, args, "once")
            assert replay and record["task_id"] == task["task_id"]
            assert record["status"] == "succeeded" and not reopened._futures
            assert reopened.reports.get(record["report_id"]) == report
        finally:
            reopened.shutdown()
