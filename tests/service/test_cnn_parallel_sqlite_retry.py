"""Real SQLite + owned node/candidate processes; one synthetic CPU epoch."""

import hashlib
import json
import os
from copy import deepcopy

import onnx
import pytest

from dsnnml.service.cnn_parallel_authority import reconstruct_parallel_contexts
from dsnnml.service.cnn_parallel_pipeline import execute_parallel_search
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_cnn_api import _dataset, _request
from tests.service.test_cnn_parallel_authority import fixture


def _fail_publication(context):
    from dsnnml.service import cnn_parallel_delivery

    original = cnn_parallel_delivery._publish
    def fail(*args, **kwargs):
        raise OSError("owned source publication failure")
    cnn_parallel_delivery._publish = fail
    try:
        return execute_parallel_search(context)
    finally:
        cnn_parallel_delivery._publish = original


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision required")
def test_real_control_plane_retry_reuses_checkpoint_and_exports(tmp_path):
    _, records = fixture(tmp_path)
    path = tmp_path / "data.npz"
    _dataset(path)
    order = {**_request(path), "order_id": "order", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1,
        hpo={"search_space": {"lr": [.001]}, "max_trials": 1, "timeout_seconds": 120, "seed": 9})
    repository = ProductionOrderRepository(tmp_path)
    repository.reserve(order=order, job_id="root", request_fingerprint="test", idempotency_key=None)
    for name, record in records.items():
        record["order"] = deepcopy(order)
        (tmp_path / name / "order.json").write_text(json.dumps(order), encoding="utf-8")
        repository.upsert_run(record["run"])
    contexts = reconstruct_parallel_contexts(repository, tmp_path, "child")["contexts"]
    def status(name, value):
        records[name]["run"]["status"] = value
        repository.upsert_run(records[name]["run"])
        (tmp_path / name / "status.json").write_text(json.dumps(records[name]["run"]), encoding="utf-8")
    def execute(name, function):
        context = contexts[name]
        request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("CNNFieldEncoder", function))
        return NodeProcessExecutor(timeout_seconds=90, require_parent_death_containment=True).execute(
            registry, request, observer=StageManifestStore(tmp_path / name / "stages"))
    status("root", "running")
    with pytest.raises(NodeExecutionError, match="owned source publication failure"):
        execute("root", _fail_publication)
    status("root", "failed")
    source = tmp_path / "root"
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    receipt = json.loads(next((source / "hpo").glob("*/parallel-supervised-exit.json")).read_bytes())
    from dsnnml.service.cnn_search_numerical import parallel_observation
    from dsnnml.service.cnn_search_preview import preview_hpo_numerical

    _, expected = parallel_observation(repository, tmp_path, "root")
    preview = preview_hpo_numerical(repository, tmp_path, "root", expected, parallel=True)
    assert preview["checked_trials"] == [{"trial": 1, "completed_epoch": 1, "completed_batches": 0}]
    assert preview["recovery_authorized"] is False
    result = execute("child", execute_parallel_search)
    state = json.loads(next((tmp_path / "child/hpo").glob("*/parallel-search-state.json")).read_bytes())
    assert state["phase"] == "delivered" and state["reserved_epochs"] == 1
    assert state["inherited_budget"]["actions"][0]["action"] == "reuse"
    assert state["inherited_budget"]["prior_elapsed_seconds"] == receipt["elapsed_seconds_upper_bound"]
    events = next((tmp_path / "child/hpo").glob("*/trial-001/events.jsonl"))
    assert not any(json.loads(line)["event"] == "epoch" for line in events.read_text().splitlines())
    onnx.checker.check_model(onnx.load(result.artifacts["model"]))
    assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
