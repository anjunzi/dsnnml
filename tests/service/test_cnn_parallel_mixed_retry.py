"""Mixed recovery: one-slot pending harness and real two-slot partial source."""

import hashlib
import json
import os
import threading

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_parallel_execution import _candidate_objective
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.cnn_parallel_pipeline import execute_parallel_search
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry, NodeRuntimeResources
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait


def _source(context):
    if context.runtime.metadata.get("resume_source_run_id"):
        return execute_cnn_field(context)
    original = ParallelSearchJournal.complete
    def finish_first(journal, number, record, **kwargs):
        original(journal, number, record, **kwargs)
        if number == 1:
            raise RuntimeError("owned fault before second candidate reservation")
    ParallelSearchJournal.complete = finish_first
    try:
        return execute_parallel_search(context, max_workers=1)
    finally:
        ParallelSearchJournal.complete = original


def _registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _source))
    return registry


def _held_objective(payload, observer):
    runtime = NodeRuntimeResources.from_dict(payload["runtime"])
    def observed():
        observer()
        if runtime.local_workspace().name == "trial-002":
            # Parent continues servicing trial 1. Its mixed-state fault must
            # terminate this owned worker; timeout prevents an unbounded wait.
            threading.Event().wait(30)
            raise RuntimeError("mixed-state fault coordination expired")
    return _candidate_objective(payload, observed)


def _partial_source(context):
    if context.runtime.metadata.get("resume_source_run_id"):
        return execute_cnn_field(context)
    from dsnnml.service import cnn_parallel_execution

    complete = ParallelSearchJournal.complete
    progress = ParallelSearchJournal.record_progress
    objective = cnn_parallel_execution._candidate_objective
    def fail_when_mixed(journal):
        first, second = journal.state["candidates"]
        if first["status"] == "completed" and second["checkpoint_pointer"] is not None:
            raise RuntimeError("owned two-slot completed/partial fault")
    def completed(journal, number, record, **kwargs):
        complete(journal, number, record, **kwargs)
        fail_when_mixed(journal)
    def progressed(journal, number):
        progress(journal, number)
        fail_when_mixed(journal)
    ParallelSearchJournal.complete = completed
    ParallelSearchJournal.record_progress = progressed
    cnn_parallel_execution._candidate_objective = _held_objective
    try:
        return execute_cnn_field(context)
    finally:
        ParallelSearchJournal.complete = complete
        ParallelSearchJournal.record_progress = progress
        cnn_parallel_execution._candidate_objective = objective


def _partial_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _partial_source))
    return registry


@pytest.mark.skipif(os.name != "nt", reason="owned Windows supervision required")
@pytest.mark.parametrize("partial", [False, True])
def test_http_mixed_candidate_recovery(tmp_path, partial):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2 if partial else 1,
        hpo={"search_space": {"lr": [.001, .003]}, "max_trials": 2,
             "timeout_seconds": 120, "seed": 9, "workers": 2})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_partial_registry if partial else _registry))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(execution_backends=backends))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        root = app.state.manager._job_dir(source)
        source_journal = next((root / "hpo").glob("*/parallel-search-state.json"))
        original = json.loads(source_journal.read_bytes())
        assert original["max_workers"] == (2 if partial else 1)
        assert [item["status"] for item in original["candidates"]] == ["completed", "reserved" if partial else "pending"]
        assert original["reserved_epochs"] == (4 if partial else 1)
        if partial:
            assert original["candidates"][1]["checkpoint_pointer"]["manifest"]["completed_epoch"] == 1
            assert len(original["worker_exits"]) == 2
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        retry = client.post(f"/jobs/{source}/retry", json={})
        assert retry.status_code == 202, retry.text
        child = retry.json()["job_id"]
        done = _wait(client, child)
        assert done["status"] == "succeeded", done
        target = app.state.manager._job_dir(child)
        journal = next((target / "hpo").glob("*/parallel-search-state.json"))
        state = json.loads(journal.read_bytes())
        assert state["max_workers"] == 2 and state["phase"] == "delivered"
        assert state["reserved_epochs"] == (5 if partial else 2)
        actions = state["inherited_budget"]["actions"]
        assert [a["action"] for a in actions] == ["reuse", "resume" if partial else "start"]
        assert [a["additional_reserved_epochs"] for a in actions] == [0, 1]
        if partial:
            assert actions[1]["required_progress"] == [1, 0]
        for number, expected in ((1, 0), (2, 1)):
            events = [json.loads(line) for line in (journal.parent / f"trial-{number:03d}/events.jsonl").read_text().splitlines()]
            assert sum(e["event"] == "epoch" for e in events) == expected
        assert state["candidates"][0]["record"] == original["candidates"][0]["record"]
        onnx.checker.check_model(onnx.load(str(target / "onnx/blackbox_step.onnx")))
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
