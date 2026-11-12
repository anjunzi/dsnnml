"""Real vector-request worker exits; probes deliberately perform no training."""

import json
import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_supervision import (
    MultiTPEStopRecorder,
    inspect_multi_tpe_stopped,
    inspect_seeded_tpe_stopped,
    inspect_tpe_stopped,
)
from tests.service.test_tpe_supervision import _crashed, _failed, _success, prepared
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned Job stop")
@pytest.mark.parametrize("outcome", ["success", "failed", "crashed"])
def test_vector_worker_stop_is_contract_and_priority_bound(tmp_path, outcome):
    order, _, root = prepared(tmp_path)
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["multi_objective"] = specification()["multi_objective"]
    context = prepare_multi_tpe_order(order, root, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    recorder = MultiTPEStopRecorder(request, order)
    with pytest.raises(FileNotFoundError):
        inspect_multi_tpe_stopped(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder",
        {"success": _success, "failed": _failed, "crashed": _crashed}[outcome]))

    def execute():
        return NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)

    if outcome == "success":
        assert execute().metrics["owned_probe"] == 1
    else:
        with pytest.raises(NodeExecutionError):
            execute()
    evidence = inspect_multi_tpe_stopped(request, order)
    assert evidence["tree_exit_status"] == "observed_empty_owned_job"
    assert evidence["exitcode"] == (85 if outcome == "crashed" else 0)
    assert not evidence["recovery_authorized"]
    assert not (root / "tpe").exists()
    raw = (root / "tpe-supervised-exit.json").read_bytes()
    assert json.loads(raw)["binding"]["version"] == "tpe-multi-supervision-v1"
    for inspect in (inspect_tpe_stopped, inspect_seeded_tpe_stopped):
        with pytest.raises(ValueError):
            inspect(request, order)
    with pytest.raises(ValueError):
        recorder.record(json.loads(raw)["stopped"])
    hpo["multi_objective"]["selection"]["priority"].reverse()
    with pytest.raises(ValueError):
        inspect_multi_tpe_stopped(request, order)
    assert (root / "tpe-supervised-exit.json").read_bytes() == raw
