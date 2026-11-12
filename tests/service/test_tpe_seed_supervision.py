"""Actual owned process stop evidence; no multi-seed training or retry dispatch."""

import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_supervision import (
    SeededTPEStopRecorder,
    inspect_seeded_tpe_stopped,
    inspect_tpe_stopped,
)
from tests.service.test_tpe_seed_order import order_fixture
from tests.service.test_tpe_supervision import _crashed, _failed, _success


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned Job stop")
@pytest.mark.parametrize("outcome", ["success", "failed", "crashed"])
def test_owned_seeded_request_stopped_and_policy_bound(tmp_path, outcome):
    order = order_fixture(tmp_path)
    context = prepare_seeded_tpe_order(order, tmp_path / "run", "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    recorder = SeededTPEStopRecorder(request, order)
    with pytest.raises(FileNotFoundError):
        inspect_seeded_tpe_stopped(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", {"success": _success, "failed": _failed, "crashed": _crashed}[outcome]))
    def run():
        return NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
    if outcome == "success":
        assert run().metrics["owned_probe"] == 1
    else:
        with pytest.raises(NodeExecutionError):
            run()
    evidence = inspect_seeded_tpe_stopped(request, order)
    assert evidence["tree_exit_status"] == "observed_empty_owned_job" and not evidence["recovery_authorized"]
    assert evidence["exitcode"] == (85 if outcome == "crashed" else 0)
    with pytest.raises(ValueError):
        inspect_tpe_stopped(request, order)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["repetitions"]["delivery_seed"] = 3
    with pytest.raises(ValueError):
        inspect_seeded_tpe_stopped(request, order)
