"""Real CPU/HTTP launch gates; no public recovery authorization claim."""

import json
from functools import partial

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import pod_launch_authority as launch
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.pod_process_ownership import inspect_pod_ownership
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def _observe_bound_then_execute(context, db_path):
    snapshot = ReadOnlyRunRepository(db_path).get_run_with_order(context.runtime.run_id)
    value = snapshot["run"][launch.FIELD]
    assert value["invocation_returned"] is False
    node = value["processes"]["node"]
    assert node["state"] == "bound"
    reference = node["record"]
    observed = inspect_pod_ownership(reference["path"], expected_sha256=reference["sha256"],
        run_id=context.runtime.run_id, component=context.component, request_sha256=node["request_sha256"],
        owner_must_be_stopped=False)
    assert observed["status"] == "running"
    (context.runtime.local_workspace() / "gate-was-bound").touch()
    return build_production_node_runner(context.component).run(context)


def _registry(component, db_path):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_observe_bound_then_execute, db_path=db_path)))
    return registry


def runner(jobs):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, db_path=str(jobs / "control_plane.sqlite3"))))
    return DefaultJobRunner(execution_backends=backends)


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("component", ["projection", "identification"])
def test_actual_node_observes_committed_authority_before_algorithm(tmp_path, mode, component):
    jobs = tmp_path / "jobs"
    body = (projection_order if component == "projection" else identification_order)(tmp_path)
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode, runner=runner(jobs))) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run_id = response.json()["job_id"]
        status = _wait(client, run_id)
        assert status["status"] == "succeeded", status
        assert launch.FIELD not in status
        assert "pod_launch_token" not in client.get("/jobs/" + run_id + "/stages").text
    value = ReadOnlyRunRepository(jobs / "control_plane.sqlite3").get_run_with_order(run_id)["run"][launch.FIELD]
    assert value["invocation_returned"] is True
    assert set(value["processes"]) == ({"node", "run"} if mode == "process" else {"node"})
    record = value["processes"]["node"]["record"]
    assert (jobs / run_id / "gate-was-bound").exists()
    observed = inspect_pod_ownership(record["path"], expected_sha256=record["sha256"], run_id=run_id,
        component=record["component"], request_sha256=record["request_sha256"], owner_must_be_stopped=False)
    assert observed["status"] == "stopped"
    assert observed["retry_authorized"] is False


@pytest.mark.parametrize("fault", ["record", "binding"])
def test_node_record_or_authority_write_failure_never_releases_gate(tmp_path, monkeypatch, fault):
    jobs = tmp_path / "jobs"
    if fault == "record":
        def fail_record(*args, **kwargs):
            raise OSError("injected record write failure")
        monkeypatch.setattr(launch, "record_pod_ownership", fail_record)
    else:
        original = launch._json_dump
        def fail_binding(value):
            if value.get(launch.FIELD, {}).get("processes", {}).get("node", {}).get("state") == "bound":
                raise OSError("injected authority write failure")
            return original(value)
        monkeypatch.setattr(launch, "_json_dump", fail_binding)
    with TestClient(create_app(jobs_dir=jobs, runner=runner(jobs))) as client:
        response = client.post("/production-orders", json=projection_order(tmp_path))
        assert response.status_code == 202, response.text
        run_id = response.json()["job_id"]
        status = _wait(client, run_id)
        assert status["status"] == "failed", status
        assert "injected" in status["error"]
        assert client.get("/jobs/" + run_id + "/bundle").status_code != 200
    value = ReadOnlyRunRepository(jobs / "control_plane.sqlite3").get_run_with_order(run_id)["run"][launch.FIELD]
    assert value["invocation_returned"] is True
    assert value["processes"]["node"]["state"] == "aborted_before_release"
    assert not (jobs / run_id / "gate-was-bound").exists()
    record = jobs / run_id / "pod-processes.json"
    assert record.exists() is (fault == "binding")  # preserve partial transaction evidence
    if record.exists():
        assert json.loads(record.read_text())["run_id"] == run_id


def test_isolated_run_binding_failure_does_not_enter_runner(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    def fail_bind(*args, **kwargs):
        raise OSError("injected isolated Run binding failure")
    monkeypatch.setattr(launch, "bind", fail_bind)
    with TestClient(create_app(jobs_dir=jobs, execution_mode="process", runner=runner(jobs))) as client:
        response = client.post("/production-orders", json=projection_order(tmp_path))
        assert response.status_code == 202, response.text
        run_id = response.json()["job_id"]
        result = _wait(client, run_id)
        assert result["status"] == "failed" and "injected isolated Run" in result["error"], result
    value = ReadOnlyRunRepository(jobs / "control_plane.sqlite3").get_run_with_order(run_id)["run"][launch.FIELD]
    assert value["invocation_returned"] is True
    assert set(value["processes"]) == {"run"}
    assert value["processes"]["run"]["state"] == "aborted_before_release"
    assert not (jobs / run_id / "pod-processes.json").exists()
    assert not (jobs / run_id / "gate-was-bound").exists()
