"""Root canceled terminal ownership, canceled closure and interrupted replication."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_failure as evidence
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionRequest, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_failure_completion import (
    close_root_training_cancellation,
    close_root_training_failure,
)
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import TPEStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_canceled_root_replication_does_not_become_failed(tmp_path, monkeypatch, point):
    repo, root = _setup(tmp_path)
    monkeypatch.setattr(evidence, "inspect_tpe_attempt", lambda *a, **k: {"phase": "canceled", "charged_seconds": 5., "reserved_epochs": 2})
    monkeypatch.setattr(evidence, "inspect_tpe_stopped", lambda *a: {"elapsed_seconds_upper_bound": 7.})

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if point and phase == point:
                raise CancellationRequested("close interruption", phase)
            return super().raise_if_requested(phase)

    if point:
        with pytest.raises(CancellationRequested):
            close_root_training_cancellation(repo, tmp_path, root.name, reason="stop", cancellation_token=Cancel())
        assert repo.get_run(root.name)["status"] == ("running" if point.endswith("before_commit") else "canceled")
    final, reused = close_root_training_cancellation(repo, tmp_path, root.name, reason="stop")
    assert reused == bool(point) and final["status"] == "canceled"
    assert json.loads((root / "status.json").read_text()) == final
    files = _files(root)
    assert close_root_training_cancellation(repo, tmp_path, root.name, reason="stop") == (final, True)
    assert _files(root) == files
    source = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=source, initial_run=child(source, "not-failed"))


@pytest.mark.parametrize("phase,close", [("failed", close_root_training_cancellation), ("canceled", close_root_training_failure)])
def test_opposite_lifecycle_is_rejected_without_writes(tmp_path, monkeypatch, phase, close):
    repo, root = _setup(tmp_path)
    monkeypatch.setattr(evidence, "inspect_tpe_attempt", lambda *a, **k: {"phase": phase, "charged_seconds": 5., "reserved_epochs": 2})
    monkeypatch.setattr(evidence, "inspect_tpe_stopped", lambda *a: {"elapsed_seconds_upper_bound": 7.})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close(repo, tmp_path, root.name, **({"reason": "stop"} if phase == "failed" else {"error": "fail"}))
    assert repo.get_run(root.name) == before and _files(root) == files


def _canceled_worker(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials

    order = json.loads((context.runtime.local_workspace() / "order.json").read_text())
    plan = prepare_tpe_order(order, context.runtime.local_workspace(), context.runtime.run_id)

    class StopAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    raise CancellationRequested("owned root stop after epoch", point)

    plan["context"].cancellation_token = StopAfterEpoch()
    execute_tpe_cnn_trials(plan["context"], plan["spec"], timeout_seconds=plan["timeout_seconds"],
                          max_reserved_epochs=plan["max_reserved_epochs"])
    raise AssertionError("cancellation hook not reached")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_cpu_root_cancel_can_close_and_reload(tmp_path):
    repo, root = _setup(tmp_path)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _canceled_worker))
    with pytest.raises(CancellationRequested):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = evidence.inspect_root_training_cancellation(reader, tmp_path, root.name)
    assert proof["phase"] == "canceled" and proof["charged_seconds"] > 0 and not proof["recovery_authorized"]
    final, reused = close_root_training_cancellation(repo, tmp_path, root.name, reason="owned root stop")
    assert not reused and final["status"] == "canceled"
    files = _files(root)
    assert evidence.inspect_closed_root_training_cancellation(reader, tmp_path, root.name)["bill_sha256"] == proof["bill_sha256"]
    assert close_root_training_cancellation(repo, tmp_path, root.name, reason="owned root stop") == (final, True)
    assert _files(root) == files and not list(root.rglob("*.onnx"))
