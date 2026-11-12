"""Restart failure is not evidence of stopped ordinary training; HTTP seam."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import sqlite3
from concurrent.futures import Future
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_service import _production_request
from tests.service.test_pod_service_exit_lifecycle import _await
from tests.service.test_service import _wait_terminal
from dsnnml.service.order_repository import ProductionOrderRepository


def _held(context):
    root = Path(context.job_dir).parent.parent
    (Path(context.job_dir) / "partial.bin").write_bytes(b"preserve unfinished work")
    (root / "runner.pid").write_text(str(os.getpid()))
    (root / "entered").touch()
    deadline = time.monotonic() + 25
    while not (root / "release").exists() and time.monotonic() < deadline:
        time.sleep(.02)
    raise RuntimeError("owned gate stopped; never train")


def _host(root, mode):
    root = Path(root)
    with TestClient(create_app(jobs_dir=root / "jobs", runner=_held, execution_mode=mode)) as client:
        response = client.post("/production-orders", json=_production_request())
        assert response.status_code == 202, response.text
        (root / "accepted.json").write_text(json.dumps(response.json()))
        assert _await(lambda: (root / "exit").exists(), 45)
        os._exit(74)


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_restart_without_stop_authority_refuses_retry_and_preserves_partial(tmp_path, mode):
    alive, close = lambda: False, lambda: None
    with (tmp_path / "host.log").open("wb") as log:
        host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_restart_stop_fence_api", str(tmp_path), mode],
                                stdout=log, stderr=log)
        try:
            assert _await(lambda: (tmp_path / "entered").exists() or host.poll() is not None, 30)
            assert host.poll() is None, (tmp_path / "host.log").read_text(errors="replace")
            assert _await(lambda: (tmp_path / "accepted.json").exists(), 5)
            source = json.loads((tmp_path / "accepted.json").read_text())["job_id"]
            partial = tmp_path / "jobs" / source / "partial.bin"
            raw = partial.read_bytes()
            if mode == "process":
                from tests.service.test_pod_service_exit_lifecycle import _observe_node
                alive, close = _observe_node(int((tmp_path / "runner.pid").read_text()))
            (tmp_path / "exit").touch()
            assert host.wait(timeout=5) == 74
            with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
                assert client.get(f"/jobs/{source}").json()["status"] == "failed"
                before = client.get("/jobs").json()
                preview = client.post(f"/jobs/{source}/retry/validate", json={})
                assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
                assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
                response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "after-exit"})
                assert response.status_code == 409 and response.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
                assert client.get("/jobs").json() == before
                assert partial.read_bytes() == raw
                # A stale ordinary status writer cannot clear the server fence.
                repository = ProductionOrderRepository(tmp_path / "jobs")
                stale = repository.get_run(source)
                stale.pop("restart_stop_unverified")
                stale["error"] = "ordinary failed status"
                repository.upsert_run(stale)
                assert client.post(f"/jobs/{source}/retry/validate", json={}).json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
                assert "restart_stop_unverified" not in client.get(f"/jobs/{source}").json()
            with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as restarted:
                assert restarted.post(f"/jobs/{source}/retry", json={}).status_code == 409
                assert partial.read_bytes() == raw
        finally:
            (tmp_path / "release").touch()
            (tmp_path / "exit").touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            try:
                assert _await(lambda: not alive(), 5)
            finally:
                close()


def _storage_fault(jobs, source, mutate):
    with closing(sqlite3.connect(str(jobs / "control_plane.sqlite3"))) as connection, connection:
        raw = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source,)).fetchone()[0]
        value = json.loads(raw)
        mutate(value)
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(value), source))


@pytest.mark.parametrize("fault", ["ancestor", "legacy"])
def test_unproven_ancestor_and_legacy_restart_refuse_without_repair(tmp_path, fault):
    calls = []
    def fail(context):
        calls.append(context.job_id)
        raise RuntimeError("ordinary fixture failure")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=fail)) as client:
        source = client.post("/production-orders", json=_production_request()).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "failed"
        child = client.post(f"/jobs/{source}/retry", json={}).json()["job_id"]
        assert _wait_terminal(client, child)["status"] == "failed"
        if fault == "legacy":
            _storage_fault(jobs, source, lambda run: run.update(error="服务重启前被中断（孤儿任务，无 worker 接管）"))
        else:
            _storage_fault(jobs, source, lambda run: run.update(restart_stop_unverified=False))
        saved = ProductionOrderRepository(jobs).get_run(source)
        before = client.get("/jobs").json()
        preview = client.post(f"/jobs/{child}/retry/validate", json={})
        assert not preview.json()["eligible"] and preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
        rejected = client.post(f"/jobs/{child}/retry", json={})
        assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
        assert calls == [source, child] and client.get("/jobs").json() == before
        assert ProductionOrderRepository(jobs).get_run(source) == saved


def test_stop_fence_changed_after_admission_blocks_before_runner(tmp_path, monkeypatch):
    calls = []
    def fail(context):
        calls.append(context.job_id)
        raise RuntimeError("ordinary fixture failure")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=fail)) as client:
        source = client.post("/production-orders", json=_production_request()).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "failed"
        queue = []
        def hold(function, *args):
            queue.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, "submit", hold)
            accepted = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued"})
        assert accepted.status_code == 202
        child = accepted.json()["job_id"]
        _storage_fault(jobs, source, lambda run: run.update(restart_stop_unverified={"reason": "service_restart"}))
        function, args = queue.pop()
        function(*args)
        status = _wait_terminal(client, child)
        assert status["status"] == "failed" and "停止凭据" in status["error"]
        assert calls == [source] and client.get(f"/jobs/{child}/model").status_code == 409
        replay = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued"})
        assert replay.status_code == 202 and replay.json()["job_id"] == child
        assert calls == [source]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Actual Linux TPE platform rejection")
def test_real_linux_tpe_opt_in_does_not_bypass_owned_runtime_gate(tmp_path):
    from tests.service.test_tpe_admission import prepared
    order, _, _ = prepared(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", tpe_submission_enabled=True,
                              tpe_data_roots=[tmp_path])) as client:
        before = client.get("/jobs").json()
        response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "linux-reject"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "TPE_RUNTIME_UNAVAILABLE"
        assert client.get("/jobs").json() == before


if __name__ == "__main__":
    _host(sys.argv[1], sys.argv[2])
