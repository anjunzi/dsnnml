import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import transition_dataset_task_manager as tasks
from dsnnml.service.app import create_app


def body(key):
    ref = dict(job_id="source", model_sha256="a" * 64, input_names=["x"], input_units=["1"],
               output_names=["y"], output_units=["1"])
    return dict(high=ref, low=ref, artifact=dict(artifact_id="mock", uri="C:/mock.parquet", kind="dataset", format="parquet",
                version="1", checksum="sha256:" + "b" * 64, metadata={"contract_id": "timeseries-supervised-v1"}),
                input_columns=["x"], time_column="t", row_start=0, row_stop=1, idempotency_key=key,
                window=dict(t_start=0., t_end=1., smoothness="c1"))


@pytest.mark.parametrize("mode", ["cancel", "shutdown"])
def test_running_pending_and_reopen(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(tasks.TransitionDatasetTaskManager, "check_source", lambda *a: None)
    ready = Event()

    def evaluate(*a, **kw):
        ready.set()
        for _ in range(500):
            kw["check_cancelled"]()
            time.sleep(.01)
        pytest.fail("expected stop")

    monkeypatch.setattr(tasks, "evaluate_transition_parquet", evaluate)
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    prefix = "/transitions/datasets/tasks/"
    with TestClient(app) as client:
        response = client.post("/transitions/datasets/tasks", json=body("running"))
        assert response.status_code == 202, response.text
        running = response.json()["task_id"]
        assert ready.wait(5)
        pending = client.post("/transitions/datasets/tasks", json=body("pending")).json()["task_id"]
        assert client.get(prefix + pending).json()["status"] == "pending"
        assert client.post(prefix + pending + "/cancel").json()["status"] == "canceled"
        if mode == "cancel":
            assert client.post(prefix + running + "/cancel").status_code == 200
            app.state.transition_dataset_tasks._futures[running].result(timeout=5)
            assert client.get(prefix + running).json()["status"] == "canceled"
        assert client.get("/jobs").json()["jobs"] == []
    with TestClient(create_app(jobs_dir=jobs)) as client:
        result = client.get(prefix + running).json()
        assert result["status"] == ("canceled" if mode == "cancel" else "failed")
        assert result["report_id"] is None
        assert client.post("/transitions/datasets/tasks", json=body("running")).json()["idempotent_replay"]
        assert not (jobs / "transition_dataset_reports").exists()


def test_write_failure_and_live_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.TransitionDatasetTaskManager, "check_source", lambda *a: None)
    monkeypatch.setattr(tasks, "evaluate_transition_parquet", lambda *a, **kw: {})
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as first, TestClient(create_app(jobs_dir=jobs)) as second:
        assert first.get("/transitions/datasets/tasks/missing").status_code == 404
        assert second.get("/transitions/datasets/tasks/missing").status_code == 503

        def fail(report):
            raise OSError("injected")

        monkeypatch.setattr(app.state.transition_dataset_tasks.reports, "put", fail)
        task = first.post("/transitions/datasets/tasks", json=body("write")).json()["task_id"]
        app.state.transition_dataset_tasks._futures[task].result(timeout=5)
        result = first.get("/transitions/datasets/tasks/" + task).json()
        assert result["status"] == "failed" and result["report_id"] is None
        assert not (jobs / "transition_dataset_reports").exists()
