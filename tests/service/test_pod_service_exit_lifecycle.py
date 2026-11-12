"""Abrupt exit of an owned test service, not machine power-loss acceptance."""

import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.pod_process_ownership import inspect_pod_ownership
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def _gated_node(context, root):
    root = Path(root)
    with (root / "node.json").open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "parent": os.getppid(), "run_id": context.runtime.run_id}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    # Bounded CPU-free stand-in for a long numerical operation; never runs forever.
    deadline = time.monotonic() + 20
    while not (root / "release-node").exists() and time.monotonic() < deadline:
        with (root / "heartbeat").open("ab") as stream:
            stream.write(b".")
            stream.flush()
        time.sleep(.05)
    return build_production_node_runner(context.component).run(context)


def _registry(component, root):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_gated_node, root=root)))
    return registry


def _service(root, force_containment, mode, component):
    root = Path(root)
    backends = NodeExecutionBackendRegistry()
    factory = partial(NodeProcessExecutor, require_parent_death_containment=True) if force_containment else NodeProcessExecutor
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(root)), executor_factory=factory))
    with TestClient(create_app(jobs_dir=root / "jobs", runner=DefaultJobRunner(execution_backends=backends),
                              execution_mode=mode)) as client:
        make_order = projection_order if component == "projection" else identification_order
        response = client.post("/production-orders", json=make_order(root))
        assert response.status_code == 202, response.text
        with (root / "accepted.json").open("x", encoding="utf-8") as stream:
            json.dump({**response.json(), "service_pid": os.getpid()}, stream)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if (root / "exit-service").exists():
                os._exit(74)
            time.sleep(.05)
        raise RuntimeError("test service exit gate was not released")


def _await(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.05)
    return bool(predicate())


def _observe_node(pid):
    """Read-only process observation pinned to a handle or Linux start identity."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        assert handle, "test child must be alive before parent exit"
        def running():
            result = kernel.WaitForSingleObject(wintypes.HANDLE(handle), 0)
            assert result in (0, 258), result
            return result == 258
        return running, lambda: kernel.CloseHandle(wintypes.HANDLE(handle))
    path = Path("/proc") / str(pid) / "stat"
    def identity():
        try:
            fields = path.read_text().rsplit(") ", 1)[1].split()
            return fields[0], fields[19]
        except (FileNotFoundError, ProcessLookupError):
            return None
    original = identity()
    assert original and original[0] != "Z"
    def running():
        current = identity()
        return current is not None and current[1] == original[1] and current[0] != "Z"
    return running, lambda: None


@pytest.mark.skipif(os.name != "nt" and not sys.platform.startswith("linux"), reason="Windows/Linux containment")
@pytest.mark.parametrize("force_containment", [False, True], ids=["default", "explicit-containment"])
@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("component", ["projection", "identification"])
def test_service_abrupt_exit_stops_owned_pod_node(tmp_path, force_containment, mode, component):
    root = Path(__file__).resolve().parents[2]
    with (tmp_path / "service.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_pod_service_exit_lifecycle",
                                    str(tmp_path), str(int(force_containment)), mode, component], cwd=str(root), stdout=log, stderr=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        running, close = lambda: False, lambda: None
        owner_running, owner_close = lambda: False, lambda: None
        try:
            assert _await(lambda: (tmp_path / "heartbeat").exists() or process.poll() is not None, 30)
            assert process.poll() is None, (tmp_path / "service.log").read_text(errors="replace")
            node = json.loads((tmp_path / "node.json").read_text())
            assert _await(lambda: (tmp_path / "accepted.json").exists(), 5)
            accepted = json.loads((tmp_path / "accepted.json").read_text())
            # Windows venv launcher PID can differ from the service interpreter.
            assert (node["parent"] == accepted["service_pid"]) is (mode == "thread")
            assert node["pid"] not in (os.getpid(), accepted["service_pid"])
            running, close = _observe_node(node["pid"])
            if mode == "process":
                owner_running, owner_close = _observe_node(node["parent"])
            assert running()
            (tmp_path / "exit-service").touch()
            assert process.wait(timeout=10) == 74
            assert _await(lambda: not running(), 5), "owned POD node survived abrupt service exit"
            assert _await(lambda: not owner_running(), 5), "isolated Run owner survived service exit"
        finally:
            # Release only our fixture; never terminate a process by an untrusted PID.
            (tmp_path / "release-node").touch()
            (tmp_path / "exit-service").touch()
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            stopped = _await(lambda: not running(), 20)
            owner_stopped = _await(lambda: not owner_running(), 20)
            close()
            owner_close()
            assert stopped, "owned test node failed to stop within fixture deadline"
            assert owner_stopped, "owned isolated Run failed to stop within fixture deadline"

    # Observation above proves test-owned processes stopped; a persisted failed
    # status alone is not that proof. Reopen service and use real HTTP retry.
    source = accepted["job_id"]
    repository = ReadOnlyRunRepository(tmp_path / "jobs/control_plane.sqlite3")
    authority = repository.get_run_with_order(source)["run"]["pod_launch_authority"]
    assert authority["invocation_returned"] is False
    reference = authority["processes"]["node"]["record"]
    original_record = Path(reference["path"]).read_bytes()
    observed = inspect_pod_ownership(reference["path"], expected_sha256=reference["sha256"],
        run_id=source, component=reference["component"], request_sha256=reference["request_sha256"],
        owner_must_be_stopped=True)
    assert observed["status"] == "stopped" and observed["retry_authorized"] is False
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", execution_mode=mode)) as client:
        assert client.get("/jobs/" + source).json()["status"] == "failed"
        assert "pod_launch_authority" not in client.get("/jobs/" + source).json()
        assert client.get("/jobs/" + source + "/bundle").status_code != 200
        retry_body = {"idempotency_key": "after-service-exit"}
        response = client.post("/jobs/" + source + "/retry", json=retry_body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        assert target != source
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert client.get("/jobs/" + target + "/bundle").status_code == 200
        stages = client.get("/jobs/" + target + "/stages").json()
        assert len(stages) == 1 and not stages[0].get("cache_origin"), stages
        card = client.get("/jobs/" + target + "/card").json()
        assert card["job_id"] == target
        assert card["training"]["training_performed"] is (component == "identification")
        assert client.post("/jobs/" + source + "/retry", json=retry_body).json()["job_id"] == target
        assert client.get("/jobs/" + source).json()["status"] == "failed"
        assert repository.get_run_with_order(source)["run"]["pod_launch_authority"] == authority
        assert Path(reference["path"]).read_bytes() == original_record


@pytest.mark.skipif(os.name != "nt", reason="Windows Job assignment failure")
@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
def test_failed_windows_containment_never_enters_pod_algorithm(tmp_path, monkeypatch, mode, make_order):
    def failure(process):
        return None, "injected Job assignment failure"
    if mode == "thread":
        monkeypatch.setattr("dsnnml.service.node_worker.create_windows_job", failure)
    else:
        monkeypatch.setattr("dsnnml.service.job_manager.JobManager._create_windows_job", staticmethod(failure))
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(tmp_path))))
    (tmp_path / "release-node").touch()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", execution_mode=mode,
                              runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post("/production-orders", json=make_order(tmp_path))
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        result = _wait(client, source)
        assert result["status"] == "failed" and "parent-death containment" in result["error"], result
        assert client.get("/jobs/" + source + "/bundle").status_code != 200
    assert not (tmp_path / "node.json").exists(), "algorithm ran without required Job assignment"


if __name__ == "__main__":
    _service(sys.argv[1], bool(int(sys.argv[2])), sys.argv[3], sys.argv[4])
