"""Synthetic service/exit evidence with actual graph compilation, no training."""

import hashlib
import json
from copy import deepcopy

import pytest

from dsnnml.service.cnn_parallel_authority import (
    inspect_parallel_stopped_sources,
    reconstruct_parallel_contexts,
)
from dsnnml.service.cnn_parallel_execution import parallel_search_identity
from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.service.cnn_parallel_supervision import record_parallel_failure
from dsnnml.service.node_runner import NodeExecutionRequest
from tests.service.test_cnn_api import _dataset, _request
from tests.service.test_cnn_parallel_authority import fixture


def prepared(tmp_path):
    repository, records = fixture(tmp_path)
    path = tmp_path / "data.npz"
    _dataset(path)
    order = {**_request(path), "order_id": "order", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {
        "search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 120, "seed": 9}
    for name, record in records.items():
        record["order"] = deepcopy(order)
        (tmp_path / name / "order.json").write_text(json.dumps(order), encoding="utf-8")
    context = reconstruct_parallel_contexts(repository, tmp_path, "child")["contexts"]["root"]
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    (tmp_path / "root/hpo").mkdir()
    journal = ParallelSearchJournal(tmp_path / "root/hpo" / ("a" * 32), context)
    journal.bind_identity(parallel_search_identity(context))
    journal.record_worker_exits([])
    journal.finish("failed")
    record_parallel_failure(request, 10., tree_observation={"backend": "windows_job_object", "active_processes": 0,
        "total_processes": 1, "child_pid": 100, "supervisor_pid": 200, "exitcode": 0})
    name = hashlib.sha256((context.stage_id + "\0" + context.node_id).encode()).hexdigest()[:20]
    stages = tmp_path / "root/stages"
    stages.mkdir()
    stage = dict(status="failed", component=context.component, node_id=context.node_id, stage_id=context.stage_id,
        execution_fingerprint=context.execution_fingerprint, cache_reusable=False,
        execution_request_id=context.request_id, execution_envelope=context.envelope.to_dict(),
        inputs={key: ref.to_dict() for key, ref in context.inputs.items()},
        execution_runtime={"run_id": "root", "device": "cpu", "executor": "node_process"})
    stage_path = stages / (name + ".json")
    stage_path.write_text(json.dumps(stage), encoding="utf-8")
    return repository, records, stage_path, journal.attempt


def test_stopped_source_is_bound_read_only_and_rechecked(tmp_path):
    repository, records, stage, attempt = prepared(tmp_path)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = inspect_parallel_stopped_sources(repository, tmp_path, "child")
    assert result["resume_authorized"] is False
    assert set(result["sources"]) == {"root"}
    assert result["sources"]["root"]["receipt"]["elapsed_seconds_upper_bound"] == 10.
    result["recheck"]()
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    stage.write_bytes(stage.read_bytes() + b" ")
    with pytest.raises(ValueError, match="evidence changed"):
        result["recheck"]()


@pytest.mark.parametrize("fault", ["stage", "request", "receipt", "run"])
def test_missing_or_mismatched_stopped_source_is_rejected(tmp_path, fault):
    repository, records, stage, attempt = prepared(tmp_path)
    if fault == "stage":
        value = json.loads(stage.read_bytes())
        value["execution_runtime"]["run_id"] = "other"
        stage.write_text(json.dumps(value), encoding="utf-8")
    elif fault == "request":
        (attempt / "parallel-supervised-request.json").write_text("{}", encoding="utf-8")
    elif fault == "receipt":
        (attempt / "parallel-supervised-exit.json").unlink()
    else:
        records["root"]["run"]["status"] = "running"
    with pytest.raises((ValueError, OSError)):
        inspect_parallel_stopped_sources(repository, tmp_path, "child")
