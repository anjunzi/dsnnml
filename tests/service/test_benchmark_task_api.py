import hashlib
import time
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import benchmark_task_manager as tasks
from dsnnml.service.app import create_app
from tests.inference import test_sensitivity as fixtures
from tests.service.test_benchmark_data import args
from tests.service.test_service import _production_request, _wait_terminal

PREFIX = "/benchmark/sources/tasks/"


def test_real_inference_async_report_and_reopen(tmp_path):
    fixtures.registered.__wrapped__(tmp_path)
    raw = (tmp_path / "linear.onnx").read_bytes()
    body = dict(args(tmp_path), model_sha256=hashlib.sha256(raw).hexdigest(), idempotency_key="one")

    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"training_performed": False}

    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs, runner=deliver)
    with TestClient(app) as client:
        source = client.post("/production-orders", json=_production_request(requested_delivery_format="onnx")).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "succeeded"
        url = f"/benchmark/sources/{source}/tasks"
        result = client.post(url, json=body)
        assert result.status_code == 202, result.text
        task = result.json()["task_id"]
        app.state.benchmark_tasks._futures[task].result(timeout=30)
        result = client.get(PREFIX + task).json()
        assert result["status"] == "succeeded", result
        report = client.get(result["download_url"]).json()
        assert report["dataset_binding_verified"] and report["evaluation"]["model_execution_verified"]
        assert report["evaluation"]["report"]["report"]["all_passed"]
        assert client.post(url, json=body).json()["idempotent_replay"]
        assert client.post(url, json={**body, "row_stop": 1}).status_code == 409
        assert client.post(PREFIX + task + "/cancel").status_code == 409
        assert len(client.get("/jobs").json()["jobs"]) == 1
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("BenchmarkTaskSubmit", "BenchmarkTaskResponse"):
            assert all(p.get("description") for p in schemas[name]["properties"].values())
    (tmp_path / "timeseries.parquet").unlink()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(PREFIX + task).json()["status"] == "succeeded"
        assert client.get(result["download_url"]).json() == report
        assert client.post(url, json=body).json()["task_id"] == task
        assert client.get(PREFIX + "missing").status_code == 404


@pytest.mark.parametrize("mode", ["cancel", "shutdown"])
def test_running_pending_lifecycle(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(tasks.BenchmarkTaskManager, "check_source", lambda *a: None)
    ready = Event()

    def evaluate(*a, **kw):
        ready.set()
        for _ in range(500):
            kw["check_cancelled"]()
            time.sleep(.01)
        pytest.fail("cancellation did not reach evaluation")

    monkeypatch.setattr(tasks, "evaluate_benchmark_parquet", evaluate)
    body = dict(args(tmp_path), model_sha256="a" * 64, idempotency_key="running")
    app = create_app(jobs_dir=tmp_path / "jobs")
    url = "/benchmark/sources/injected/tasks"
    with TestClient(app) as client:
        response = client.post(url, json=body)
        assert response.status_code == 202, response.text
        running = response.json()["task_id"]
        assert ready.wait(5)
        pending = client.post(url, json={**body, "idempotency_key": "pending"}).json()["task_id"]
        assert client.get(PREFIX + pending).json()["status"] == "pending"
        assert client.post(PREFIX + pending + "/cancel").json()["status"] == "canceled"
        if mode == "cancel":
            assert client.post(PREFIX + running + "/cancel").status_code == 200
            app.state.benchmark_tasks._futures[running].result(timeout=5)
            assert client.get(PREFIX + running).json()["status"] == "canceled"
        assert client.get("/jobs").json()["jobs"] == []
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.get(PREFIX + running).json()
        assert result["status"] == ("canceled" if mode == "cancel" else "failed")
        assert result["report_id"] is None
        assert client.post(url, json=body).json()["idempotent_replay"]


def test_live_owner_and_write_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.BenchmarkTaskManager, "check_source", lambda *a: None)
    monkeypatch.setattr(tasks, "evaluate_benchmark_parquet", lambda *a, **kw: {})
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as first, TestClient(create_app(jobs_dir=jobs)) as second:
        assert first.get(PREFIX + "missing").status_code == 404
        assert second.get(PREFIX + "missing").status_code == 503

        def fail(report):
            raise OSError("injected write failure")

        monkeypatch.setattr(app.state.benchmark_tasks.reports, "put", fail)
        body = dict(args(tmp_path), model_sha256="a" * 64, idempotency_key="write")
        task = first.post("/benchmark/sources/injected/tasks", json=body).json()["task_id"]
        app.state.benchmark_tasks._futures[task].result(timeout=5)
        result = first.get(PREFIX + task).json()
        assert result["status"] == "failed" and result["report_id"] is None
        assert not (jobs / "benchmark_source_reports").exists()
