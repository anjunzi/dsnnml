"""Actual owned multi-objective training stops; no public/recovery admission."""

import json
import os
from dataclasses import replace

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_failure import inspect_multi_root_training_failure
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order
from dsnnml.service.tpe_queue import transition_queued_multi_root
from dsnnml.service.tpe_supervision import (
    MultiTPERegisteredRootStopRecorder,
    inspect_multi_tpe_stopped,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_supervised_training import _train
from tests.service.test_tpe_supervision import prepared
from tests.training.test_tpe_multi_objective_replay import specification


def _canceled_training(context):
    class CancelFirstBatch:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                raise CancellationRequested("injected vector training cancellation", point)
    return _train(replace(context, cancellation_token=CancelFirstBatch()))


def _interrupted_training(context):
    class ExitFirstBatch:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                os._exit(92)  # Owned test child only; leaves no attempt terminal.
    return _train(replace(context, cancellation_token=ExitFirstBatch()))


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned training process")
@pytest.mark.parametrize("mode", ["canceled", "interrupted"])
def test_vector_training_stop_closes_only_matching_proof(tmp_path, mode):
    order, _, root = prepared(tmp_path, candidates=2)
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(epochs=1, channels=[2])
    parameters["hpo"]["max_reserved_epochs"] = 2
    parameters["hpo"]["multi_objective"] = specification()["multi_objective"]
    plan = prepare_multi_tpe_order(order, root, "run")
    context = plan["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    repository = ProductionOrderRepository(tmp_path)
    initial = dict(job_id="run", order_id=order["order_id"], status="pending", device="cpu",
                   root_job_id="run", source_job_id="", attempt=1, delivery_options={},
                   internal_execution_contract=MULTI_CONTRACT)
    repository.reserve(order=order, job_id="run",
        request_fingerprint=repository.request_fingerprint(order, device="cpu", delivery_options={}),
        idempotency_key=None, initial_run=initial)
    (root / "status.json").write_bytes(_bytes(initial))
    transition_queued_multi_root(repository, tmp_path, "run", start=True)
    recorder = MultiTPERegisteredRootStopRecorder(repository, request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(
        "CNNFieldEncoder", _canceled_training if mode == "canceled" else _interrupted_training))
    with pytest.raises(CancellationRequested if mode == "canceled" else NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
    stopped = inspect_multi_tpe_stopped(request, order)
    assert stopped["exitcode"] == (0 if mode == "canceled" else 92)
    before = _files(root)
    proof = inspect_multi_root_training_failure(repository, tmp_path, "run", mode=mode)
    assert proof["reserved_epochs"] == 1
    assert proof["charged_seconds"] == stopped["elapsed_seconds_upper_bound"]
    assert not proof["recovery_authorized"] and not proof["closure_authorized"]
    assert _files(root) == before
    for wrong_mode in {"failed", "canceled", "interrupted"} - {mode}:
        with pytest.raises((ValueError, OSError)):
            close_multi_root_training_failure(repository, tmp_path, "run", error="wrong", mode=wrong_mode)
        assert repository.get_run("run")["status"] == "running"
        assert _files(root) == before
    # Missing owned stop cannot be replaced by caller-selected failure mode.
    stop_path = root / "tpe-supervised-exit.json"
    raw_stop = stop_path.read_bytes()
    stop_path.unlink()
    try:
        with pytest.raises((ValueError, OSError)):
            close_multi_root_training_failure(repository, tmp_path, "run", error="missing stop", mode=mode)
        assert repository.get_run("run")["status"] == "running"
    finally:
        stop_path.write_bytes(raw_stop)
    source = _files(root / "tpe")
    final, reused = close_multi_root_training_failure(repository, tmp_path, "run", error="training stopped", mode=mode)
    assert not reused and final["status"] == ("canceled" if mode == "canceled" else "failed")
    closed = inspect_multi_root_training_failure(repository, tmp_path, "run", mode=mode, closed=True)
    assert closed["reserved_epochs"] == proof["reserved_epochs"]
    assert closed["charged_seconds"] == proof["charged_seconds"]
    assert not closed["recovery_authorized"]
    assert _files(root / "tpe") == source
    before = _files(root)
    assert close_multi_root_training_failure(
        repository, tmp_path, "run", error="training stopped", mode=mode) == (final, True)
    assert _files(root) == before
