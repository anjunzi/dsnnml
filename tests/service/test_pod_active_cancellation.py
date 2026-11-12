"""Public HTTP cancellation of an entered node, using a bounded test wait.

The wait simulates a long operation without load. It is not evidence of a
particular numerical-kernel interruption or arbitrary descendant containment.
"""

import json
import os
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
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _held_node(context, root, cooperative):
    root = Path(root)
    marker = root / "entered.tmp"
    marker.write_text(json.dumps({"pid": os.getpid(), "run_id": context.runtime.run_id}), encoding="utf-8")
    marker.replace(root / "entered.json")
    deadline = time.monotonic() + 20
    while not (root / "release").exists() and time.monotonic() < deadline:
        if cooperative:
            context.cancellation_token.raise_if_requested("test_pod_node_wait")
        time.sleep(.05)
    return build_production_node_runner(context.component).run(context)


def _registry(component, root, cooperative):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_held_node, root=root, cooperative=cooperative)))
    return registry


@pytest.mark.parametrize("cooperative", [True, False], ids=["cooperative", "forced"])
@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
def test_canceled_entered_node_stops_and_stays_nonretryable_after_restart(tmp_path, cooperative, mode, make_order):
    jobs = tmp_path / "jobs"
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(tmp_path), cooperative=cooperative),
        executor_factory=partial(NodeProcessExecutor, cancel_grace_seconds=30 if cooperative else .3)))
    body = make_order(tmp_path)
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends), execution_mode=mode)) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        def close():
            pass
        try:
            assert _await(lambda: (tmp_path / "entered.json").exists(), 20), client.get("/jobs/" + source).text
            marker = json.loads((tmp_path / "entered.json").read_text(encoding="utf-8"))
            assert marker["run_id"] == source and marker["pid"] != os.getpid()
            running, close = _observe_node(marker["pid"])
            assert running()
            canceled = client.post("/jobs/" + source + "/cancel", json={"reason": "active node test"})
            assert canceled.status_code == 200, canceled.text
            result = _wait(client, source, timeout=15)
            assert result["status"] == "canceled", result
            assert result["cancel_safe_point"] == ("test_pod_node_wait" if cooperative
                                                    else "node_process_terminated_after_cancel_grace"), result
            assert _await(lambda: not running(), 5), "canceled node is still alive"
            assert client.get("/jobs/" + source + "/bundle").status_code != 200
        finally:
            (tmp_path / "release").touch()
            close()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get("/jobs/" + source).json()["status"] == "canceled"
        preview = client.post("/jobs/" + source + "/retry/validate", json={"idempotency_key": "must-not-run"})
        assert preview.status_code == 200 and preview.json()["eligible"] is False, preview.text
        assert client.post("/jobs/" + source + "/retry", json={"idempotency_key": "must-not-run"}).status_code == 409
        replayed = client.post("/production-orders", json=body)
        assert replayed.json()["job_id"] == source
        assert client.get("/jobs/" + source + "/bundle").status_code != 200
        assert len(client.get("/jobs").json()["jobs"]) == 1
