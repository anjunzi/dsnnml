import hashlib
import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import sensitivity_task_manager as tasks
from dsnnml.service.app import create_app
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401
from tests.service.test_service import _production_request, _wait_terminal


@pytest.mark.usefixtures("registered")
@pytest.mark.parametrize("mode", ["cancel", "shutdown"])
def test_running_and_pending_public_lifecycle(tmp_path, monkeypatch, mode):
    raw = (tmp_path / "linear.onnx").read_bytes()
    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"training_performed": False}
    ready = Event()
    def controlled(*args, **kwargs):
        ready.set()
        for _ in range(1000):
            kwargs["check_cancelled"]()
            time.sleep(.01)
        pytest.fail("expected cancellation or shutdown")
    monkeypatch.setattr(tasks, "evaluate_source", controlled)
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs, runner=deliver)
    with TestClient(app) as client:
        source = client.post("/production-orders", json=_production_request()).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "succeeded"
        value = dict(model_sha256=hashlib.sha256(raw).hexdigest(), analysis=request(), selection=options(), idempotency_key="running")
        first = client.post(f"/sensitivity/sources/{source}/tasks", json=value)
        assert first.status_code == 202, first.text
        running = first.json()["task_id"]
        assert ready.wait(5)
        pending = client.post(f"/sensitivity/sources/{source}/tasks", json=dict(value, idempotency_key="pending")).json()["task_id"]
        assert client.get(f"/sensitivity/tasks/{pending}").json()["status"] == "pending"
        assert client.post(f"/sensitivity/tasks/{pending}/cancel").json()["status"] == "canceled"
        if mode == "cancel":
            canceled = client.post(f"/sensitivity/tasks/{running}/cancel")
            assert canceled.status_code == 200 and canceled.json()["status"] in ("canceling", "canceled")
            app.state.sensitivity_tasks._futures[running].result(timeout=5)
            assert client.get(f"/sensitivity/tasks/{running}").json()["status"] == "canceled"
        assert len(client.get("/jobs").json()["jobs"]) == 1
    with TestClient(create_app(jobs_dir=jobs)) as client:
        result = client.get(f"/sensitivity/tasks/{running}").json()
        assert result["status"] == ("canceled" if mode == "cancel" else "failed")
        assert result["report_id"] is None and result["download_url"] is None
        if mode == "shutdown":
            assert result["error_code"] == "ANALYSIS_STOPPED"
        assert client.get(f"/sensitivity/tasks/{pending}").json()["status"] == "canceled"
        replay = client.post(f"/sensitivity/sources/{source}/tasks", json=value).json()
        assert replay["idempotent_replay"] and replay["task_id"] == running
        assert not (jobs / "sensitivity_reports").exists()


def test_second_app_cannot_take_live_dispatcher(tmp_path):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as first, TestClient(create_app(jobs_dir=jobs)) as second:
        assert first.get("/sensitivity/tasks/missing").status_code == 404
        response = second.get("/sensitivity/tasks/missing")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "ANALYSIS_DISPATCHER_UNAVAILABLE"
        assert first.get("/sensitivity/tasks/missing").status_code == 404
