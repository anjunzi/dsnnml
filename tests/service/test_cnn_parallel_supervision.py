"""Real owned node exit, synthetic failed journal; no model training."""

import json
import os
import uuid

import pytest

from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.cnn_parallel_supervision import inspect_parallel_failure
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def _failed_search(context):
    root = context.runtime.local_workspace() / "hpo"
    root.mkdir()
    journal = ParallelSearchJournal(root / uuid.uuid4().hex, context)
    journal.bind_identity({"test": "no training"})
    journal.record_worker_exits([])
    journal.finish("failed")
    raise RuntimeError("synthetic preparation failure")


def _hard_exit_search(context):
    root = context.runtime.local_workspace() / "hpo"
    root.mkdir()
    journal = ParallelSearchJournal(root / uuid.uuid4().hex, context)
    journal.bind_identity({"test": "no training"})
    os._exit(23)


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
@pytest.mark.parametrize("hard_exit", [False, True])
def test_supervisor_records_real_empty_job_and_binds_failed_journal(tmp_path, hard_exit):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    envelope = NodeExecutionEnvelope(graph_id="parallel-test", component=context.component,
        node_id=context.node_id, stage_id=context.stage_id, input_ports=("training_data",),
        output_ports=("predictions",), inputs=context.inputs, parameters=context.parameters,
        execution_fingerprint=context.execution_fingerprint)
    request = NodeExecutionRequest(request_id="parallel-test-request", envelope=envelope, runtime=context.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _hard_exit_search if hard_exit else _failed_search))
    with pytest.raises(NodeExecutionError, match="exitcode=23" if hard_exit else "synthetic preparation failure"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(registry, request)
    attempt = next((tmp_path / "run/hpo").iterdir())
    receipt = inspect_parallel_failure(request, attempt)
    assert receipt["tree_observation"]["active_processes"] == 0
    assert receipt["tree_observation"]["exitcode"] == (23 if hard_exit else 0)
    assert receipt["kind"] == ("cnn_parallel_hard_exit" if hard_exit else "cnn_parallel_reported_failure_exit")
    assert receipt["recovery_authorized"] is False
    path = attempt / "parallel-search-state.json"
    original = path.read_bytes()
    assert json.loads(original)["phase"] == ("running" if hard_exit else "failed")
    if hard_exit:
        from dsnnml.service.cnn_parallel_source import inspect_parallel_source

        with pytest.raises(ValueError, match="not terminal"):
            inspect_parallel_source(attempt, context)
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="evidence differs"):
        inspect_parallel_failure(request, attempt)
    path.write_bytes(original)
    path = attempt / "parallel-supervised-exit.json"
    value = json.loads(path.read_bytes())
    value["tree_observation"]["active_processes"] = 1
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="tree observation"):
        inspect_parallel_failure(request, attempt)
