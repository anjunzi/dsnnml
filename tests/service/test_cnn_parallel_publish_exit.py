"""Owned publication hard exits: one CPU epoch, no fit during HTTP retry."""

import hashlib
import json
import os
from contextlib import ExitStack

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait


def _interrupt(context, *, complete):
    if context.runtime.metadata.get("resume_source_run_id"):
        return execute_cnn_field(context)
    from dsnnml.service import cnn_parallel_delivery

    original = cnn_parallel_delivery._publish
    def publish(staged, execution):
        original(staged if complete else staged[:1], execution)
        os._exit(23)
    cnn_parallel_delivery._publish = publish
    try:
        return execute_cnn_field(context)
    finally:
        cnn_parallel_delivery._publish = original


def _partial(context):
    return _interrupt(context, complete=False)


def _complete(context):
    return _interrupt(context, complete=True)


def _partial_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _partial))
    return registry


def _complete_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _complete))
    return registry


@pytest.mark.skipif(os.name != "nt", reason="owned Windows supervision required")
@pytest.mark.parametrize("complete,restart", [(False, False), (True, False), (True, True)],
                         ids=["partial", "complete", "new_service"])
def test_http_reexports_after_publication_hard_exit(tmp_path, complete, restart):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1,
        hpo={"search_space": {"lr": [.001]}, "max_trials": 1,
             "timeout_seconds": 120, "seed": 9, "workers": 2})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_complete_registry if complete else _partial_registry))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(execution_backends=backends))
    with ExitStack() as stack:
        client = stack.enter_context(TestClient(app))
        submitted = client.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        source = submitted.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed", failed
        root = app.state.manager._job_dir(source)
        journal = next((root / "hpo").glob("*/parallel-search-state.json"))
        state = json.loads(journal.read_bytes())
        assert state["phase"] == "delivering"
        assert state["candidates"][0]["status"] == "completed"
        receipt = json.loads((journal.parent / "parallel-supervised-exit.json").read_bytes())
        assert receipt["kind"] == "cnn_parallel_hard_exit"
        assert receipt["tree_observation"]["active_processes"] == 0
        assert receipt["commit_window"]["observations"] == []
        assert (root / "onnx/blackbox_step.onnx").is_file()
        assert (root / "cnn/report.json").exists() is complete
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        if restart:
            stack.close()
            previous_manager = app.state.manager
            app = create_app(jobs_dir=tmp_path / "jobs")
            client = stack.enter_context(TestClient(app))
            assert app.state.manager is not previous_manager
            assert client.get(f"/jobs/{source}").json()["status"] == "failed"
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        assert child != source
        done = _wait(client, child)
        assert done["status"] == "succeeded", done
        target = app.state.manager._job_dir(child)
        child_journal = next((target / "hpo").glob("*/parallel-search-state.json"))
        child_state = json.loads(child_journal.read_bytes())
        assert child_state["phase"] == "delivered"
        assert child_state["reserved_epochs"] == 1
        assert child_state["inherited_budget"]["actions"][0]["action"] == "reuse"
        events = [json.loads(line) for line in (child_journal.parent / "trial-001/events.jsonl").read_text().splitlines()]
        assert not any(event["event"] == "epoch" for event in events)
        onnx.checker.check_model(onnx.load(str(target / "onnx/blackbox_step.onnx")))
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        assert client.get(f"/jobs/{source}").json()["status"] == "failed"
        if restart:
            stack.close()
            app = create_app(jobs_dir=tmp_path / "jobs")
            client = stack.enter_context(TestClient(app))
            assert client.get(f"/jobs/{child}").json()["status"] == "succeeded"
            assert client.get(f"/jobs/{source}").json()["status"] == "failed"
