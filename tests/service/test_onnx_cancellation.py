"""Imported CNN cancellation and ordinary failure after a durable epoch.

Only disposable node IO is gated; the wait is bounded and is not a claim about
interrupting an arbitrary numerical kernel. No old launch record is fabricated.
"""

import copy
import json
import os
import time
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path, plain_path
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_hard_exit import _model_state, _preserved_files
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _checkpoint_node(context, root, cooperative):
    root = Path(root)
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        target = plain_path(destination)
        if (target.parent.name == "in_progress" and target.name.endswith("-resume.json")
                and json.loads(io_path(target).read_text(encoding="utf-8"))["completed_epoch"] == 1):
            marker = root / "entered.tmp"
            marker.write_text(json.dumps({"pid": os.getpid(), "run_id": context.runtime.run_id}), encoding="utf-8")
            original(marker, root / "entered.json")
            if cooperative is None:
                raise RuntimeError("ordinary imported node failure after epoch1")
            deadline = time.monotonic() + 25
            while not (root / "release").exists() and time.monotonic() < deadline:
                if cooperative:
                    context.cancellation_token.raise_if_requested("test_import_checkpoint_wait")
                time.sleep(.05)
            raise RuntimeError("bounded checkpoint test gate released without cancellation")
        return result

    os.replace = replace
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original


def _registry(component, root, cooperative):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_checkpoint_node, root=root, cooperative=cooperative)))
    return registry


def _runner(root, cooperative):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(
        partial(_registry, root=str(root), cooperative=cooperative),
        executor_factory=partial(NodeProcessExecutor, timeout_seconds=60,
                                 cancel_grace_seconds=5 if cooperative else .3),
    ))
    return DefaultJobRunner(execution_backends=backends)


@pytest.fixture(scope="module")
def registration(tmp_path_factory):
    return create_registration(tmp_path_factory.mktemp("cancel-import"), 2)


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("cooperative", [True, False], ids=["cooperative", "forced"])
def test_import_checkpoint_cancel_stops_owned_node_and_cannot_retry(tmp_path, registration, mode, cooperative):
    jobs, order = order_for(tmp_path, registration)
    order["idempotency_key"] = "import-cancel-root"
    app = create_app(jobs_dir=jobs, runner=_runner(tmp_path, cooperative), execution_mode=mode)
    with TestClient(app) as client:
        submitted = client.post("/production-orders", json=order)
        assert submitted.status_code == 202, submitted.text
        source = submitted.json()["job_id"]
        def close():
            pass
        try:
            assert _await(lambda: (tmp_path / "entered.json").exists(), 45), client.get("/jobs/" + source).text
            marker = json.loads((tmp_path / "entered.json").read_text(encoding="utf-8"))
            assert marker["run_id"] == source and marker["pid"] != os.getpid()
            running, close = _observe_node(marker["pid"])
            assert running()
            preserved = _preserved_files(jobs / source)
            assert any(name.endswith("-resume.json") for name in preserved)
            canceled = client.post("/jobs/" + source + "/cancel", json={"reason": "stop after checkpoint"})
            assert canceled.status_code == 200, canceled.text
            result = _wait(client, source, timeout=20)
            assert result["status"] == "canceled", result
            assert _await(lambda: not running(), 5), "canceled imported node remains alive"
            assert result["cancel_safe_point"] == ("test_import_checkpoint_wait" if cooperative
                                                    else "node_process_terminated_after_cancel_grace")
            assert _preserved_files(jobs / source) == preserved
            assert client.get("/jobs/" + source + "/model").status_code == 409
            assert not [event for event in client.get("/jobs/" + source + "/events").json()
                        if event["event"] == "epoch" and event["epoch"] > 1]
            public = json.dumps(result)
            assert "onnx_launch_authority" not in public and "onnx_launch_token" not in public
        finally:
            (tmp_path / "release").touch()
            close()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get("/jobs/" + source).json()["status"] == "canceled"
        before = client.get("/jobs").json()
        preview = client.post("/jobs/" + source + "/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert preview.json()["issues"][0]["code"] == "JOB_NOT_RETRYABLE"
        rejected = client.post("/jobs/" + source + "/retry", json={})
        assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "JOB_NOT_RETRYABLE"
        assert client.get("/jobs").json() == before
        replay = client.post("/production-orders", json=order)
        assert replay.status_code == 202 and replay.json()["job_id"] == source, replay.text
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert client.get("/jobs/" + source + "/model").status_code == 409
        assert _preserved_files(jobs / source) == preserved


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_import_ordinary_node_failure_resumes_only_remaining_epoch(tmp_path, registration, mode):
    jobs, order = order_for(tmp_path, registration)
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(tmp_path, None), execution_mode=mode)) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed" and "ordinary imported node failure after epoch1" in failed["error"], failed
        assert client.get("/jobs/" + source + "/model").status_code == 409
    preserved = _preserved_files(jobs / source)
    assert any(name.endswith("-resume.json") for name in preserved)
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        request = {"reason": "ordinary exception", "idempotency_key": "remaining-epoch"}
        preview = client.post("/jobs/" + source + "/retry/validate", json=request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "onnx_stopped_lineage" in preview.json()["checked"]
        response = client.post("/jobs/" + source + "/retry", json=request)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_epoch"] == 1
        assert result["summary"]["resume_source_job_id"] == source
        assert [e["epoch"] for e in client.get("/jobs/" + target + "/events").json()
                if e["event"] == "epoch"] == [2]
        replay = client.post("/jobs/" + source + "/retry", json=request)
        assert replay.status_code == 202 and replay.json()["job_id"] == target
        baseline = copy.deepcopy(order)
        baseline["order_id"] = "ordinary-failure-baseline"
        submitted = client.post("/production-orders", json=baseline)
        assert submitted.status_code == 202, submitted.text
        reference = submitted.json()["job_id"]
        assert _wait(client, reference)["status"] == "succeeded"
        actual = client.get("/jobs/" + target + "/model")
        expected = client.get("/jobs/" + reference + "/model")
        assert actual.status_code == expected.status_code == 200
        assert _model_state(actual.content) == _model_state(expected.content)
        assert _preserved_files(jobs / source) == preserved
        assert client.get("/jobs/" + source).json()["status"] == "failed"
