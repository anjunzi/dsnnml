"""HTTP fault windows with injected source/evaluation; no training evidence."""

import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import lstm_coverage_task_manager as tasks
from dsnnml.service.app import create_app


def body(key="running"):
    return dict(dataset_sha256="a" * 64, split="train", columns=[0], idempotency_key=key,
                parameters=dict(bounds=[[0, 1]], input_names=["x"], input_units=["1"]))


@pytest.mark.parametrize("mode", ["cancel", "shutdown"])
def test_public_running_pending_cancel_and_shutdown(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(tasks.LSTMCoverageTaskManager, "check_source", lambda *args: None)
    ready = Event()

    def controlled(*args, **kwargs):
        ready.set()
        for _ in range(500):
            kwargs["check_cancelled"]()
            time.sleep(.01)
        pytest.fail("expected cancellation or shutdown")

    monkeypatch.setattr(tasks, "evaluate_lstm_run_coverage", controlled)
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    submit = "/coverage/lstm-runs/injected-source/tasks"
    prefix = "/coverage/lstm-runs/tasks/"
    with TestClient(app) as client:
        response = client.post(submit, json=body())
        assert response.status_code == 202, response.text
        running = response.json()["task_id"]
        assert ready.wait(5)
        pending = client.post(submit, json=body("pending")).json()["task_id"]
        assert client.get(prefix + pending).json()["status"] == "pending"
        assert client.post(prefix + pending + "/cancel").json()["status"] == "canceled"
        if mode == "cancel":
            response = client.post(prefix + running + "/cancel")
            assert response.status_code == 200
            assert response.json()["status"] in ("canceling", "canceled")
            app.state.coverage_lstm_tasks._futures[running].result(timeout=5)
            assert client.get(prefix + running).json()["status"] == "canceled"
        assert client.get("/jobs").json()["jobs"] == []
    with TestClient(create_app(jobs_dir=jobs)) as client:
        result = client.get(prefix + running).json()
        assert result["status"] == ("canceled" if mode == "cancel" else "failed")
        assert result["report_id"] is None and result["download_url"] is None
        if mode == "shutdown":
            assert result["error_code"] == "ANALYSIS_STOPPED"
        assert client.get(prefix + pending).json()["status"] == "canceled"
        replay = client.post(submit, json=body()).json()
        assert replay["idempotent_replay"] and replay["task_id"] == running
        assert not (jobs / "coverage_lstm_reports").exists()


def test_public_write_failure_never_publishes_success(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.LSTMCoverageTaskManager, "check_source", lambda *args: None)
    monkeypatch.setattr(tasks, "evaluate_lstm_run_coverage", lambda *args, **kwargs: {})
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        assert client.get("/coverage/lstm-runs/tasks/missing").status_code == 404
        manager = app.state.coverage_lstm_tasks
        calls = []

        def fail_write(report):
            calls.append(True)
            raise OSError("test write failure")

        monkeypatch.setattr(manager.reports, "put", fail_write)
        response = client.post("/coverage/lstm-runs/injected/tasks", json=body())
        assert response.status_code == 202, response.text
        task = response.json()["task_id"]
        manager._futures[task].result(timeout=5)
        result = client.get("/coverage/lstm-runs/tasks/" + task).json()
        assert calls == [True]
        assert result["status"] == "failed" and result["error_code"] == "ANALYSIS_FAILED"
        assert result["report_id"] is None and result["download_url"] is None
        assert not manager.reports.root.exists()


def test_second_app_cannot_take_live_coverage_dispatcher(tmp_path):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as first, TestClient(create_app(jobs_dir=jobs)) as second:
        assert first.get("/coverage/lstm-runs/tasks/missing").status_code == 404
        response = second.get("/coverage/lstm-runs/tasks/missing")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "ANALYSIS_DISPATCHER_UNAVAILABLE"
        assert first.get("/coverage/lstm-runs/tasks/missing").status_code == 404
