"""HTTP incomplete-candidate recovery under the existing two-epoch CPU cap."""

import hashlib
import json
import os

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait


def _interrupt_source(context):
    return _run_interruption(context)


def _hard_interrupt_source(context):
    return _run_interruption(context, hard_exit=True)


def _unrecorded_interrupt_source(context):
    return _run_interruption(context, hard_exit=True, before_record=True)


def _run_interruption(context, *, hard_exit=False, before_record=False):
    if context.runtime.metadata.get("resume_source_run_id"):
        return execute_cnn_field(context)
    original = ParallelSearchJournal.record_progress
    def interrupt(journal, number):
        if before_record:
            os._exit(23)
        original(journal, number)
        if hard_exit:
            os._exit(23)
        raise RuntimeError("HTTP stop after recorded epoch")
    ParallelSearchJournal.record_progress = interrupt
    try:
        return execute_cnn_field(context)
    finally:
        ParallelSearchJournal.record_progress = original


def _registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _interrupt_source))
    return registry


def _hard_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _hard_interrupt_source))
    return registry


def _unrecorded_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _unrecorded_interrupt_source))
    return registry


@pytest.mark.skipif(os.name != "nt", reason="owned Windows supervision")
@pytest.mark.parametrize("checkpoint_kind", ["epoch", "batch", "hard_epoch", "hard_unrecorded"])
def test_http_resumes_incomplete_candidate_without_budget_reset(tmp_path, checkpoint_kind):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2,
        hpo={"search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 120, "seed": 9, "workers": 2})
    if checkpoint_kind == "batch":
        body["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
    backends = NodeExecutionBackendRegistry()
    factory = {"hard_epoch": _hard_registry, "hard_unrecorded": _unrecorded_registry}.get(checkpoint_kind, _registry)
    backends.register(NodeProcessExecutionBackend(factory))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(execution_backends=backends))
    with TestClient(app) as client:
        submitted = client.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        source = submitted.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        root = app.state.manager._job_dir(source)
        if checkpoint_kind.startswith("hard_"):
            receipt = json.loads(next((root / "hpo").glob("*/parallel-supervised-exit.json")).read_bytes())
            assert receipt["kind"] == "cnn_parallel_hard_exit"
            assert receipt["tree_observation"]["active_processes"] == 0
            assert receipt["tree_observation"]["total_processes"] >= 2
            assert json.loads(next((root / "hpo").glob("*/parallel-search-state.json")).read_bytes())["phase"] == "running"
            if checkpoint_kind == "hard_unrecorded":
                raw_state = json.loads(next((root / "hpo").glob("*/parallel-search-state.json")).read_bytes())
                assert raw_state["candidates"][0]["checkpoint_pointer"] is None
                assert raw_state["candidates"][0]["status"] == "reserved"
                assert receipt["schema_version"] == "1.1"
                observations = receipt["commit_window"]["observations"]
                assert len(observations) == 1 and observations[0]["trial"] == 1
                assert observations[0]["checkpoint_pointer"]["manifest"]["completed_epoch"] == 1
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "parallel_journal_checkpoint_binding" in preview.json()["checked"]
        assert "checkpoint_commit_window" not in preview.json()["checked"]
        retried = client.post(f"/jobs/{source}/retry", json={})
        assert retried.status_code == 202, retried.text
        child = retried.json()["job_id"]
        done = _wait(client, child)
        assert done["status"] == "succeeded", done
        target = app.state.manager._job_dir(child)
        journal = next((target / "hpo").glob("*/parallel-search-state.json"))
        state = json.loads(journal.read_bytes())
        action = state["inherited_budget"]["actions"][0]
        progress = [0, 1] if checkpoint_kind == "batch" else [1, 0]
        assert action["action"] == "resume" and action["required_progress"] == progress
        assert state["reserved_epochs"] == 3 and state["phase"] == "delivered"
        events = [json.loads(line) for line in (journal.parent / "trial-001/events.jsonl").read_text().splitlines()]
        assert len([row for row in events if row["event"] == "epoch"]) == (2 if checkpoint_kind == "batch" else 1)
        report = json.loads((target / "cnn/report.json").read_bytes())["hpo"]
        assert report["recovery"]["mode"] == "retry"
        assert report["recovery"]["source_run_id"] == source
        assert report["recovery"]["prior_reserved_epochs"] == 2
        assert report["recovery"]["actions"][0]["required_progress"] == progress
        onnx.checker.check_model(onnx.load(str(target / "onnx/blackbox_step.onnx")))
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
