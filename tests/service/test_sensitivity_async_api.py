import hashlib
import time

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401
from tests.service.test_service import _production_request, _wait_terminal


@pytest.mark.usefixtures("registered")
def test_async_http_persistence_replay_and_report(tmp_path):
    raw = (tmp_path / "linear.onnx").read_bytes()
    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"training_performed": False}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=deliver)) as client:
        source = client.post("/production-orders", json=_production_request()).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "succeeded"
        value = dict(model_sha256=hashlib.sha256(raw).hexdigest(), analysis=request(), selection=options(), idempotency_key="once")
        response = client.post(f"/sensitivity/sources/{source}/tasks", json=value)
        assert response.status_code == 202, response.text
        task = response.json()["task_id"]
        for _ in range(200):
            status = client.get(f"/sensitivity/tasks/{task}").json()
            if status["status"] in ("succeeded", "failed", "canceled"):
                break
            time.sleep(.1)
        assert status["status"] == "succeeded", status
        assert "owner" not in status and "request" not in status
        assert client.get(status["download_url"]).status_code == 200
        assert client.post(f"/sensitivity/tasks/{task}/cancel").status_code == 409
        assert len(client.get("/jobs").json()["jobs"]) == 1
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(f"/sensitivity/tasks/{task}").json()["status"] == "succeeded"
        (jobs / source / "onnx/blackbox_step.onnx").unlink()
        replay = client.post(f"/sensitivity/sources/{source}/tasks", json=value)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        changed = dict(value, selection=dict(options(), output_name="changed"))
        assert client.post(f"/sensitivity/sources/{source}/tasks", json=changed).status_code == 409
        assert client.get("/sensitivity/tasks/missing").status_code == 404
