"""Owned CPU preparation failures against real vector checkpoints, no retraining."""

import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_delivery_preparation_supervision import (
    MultiTPEDeliveryPreparationStopRecorder,
    inspect_multi_delivery_preparation_settlement,
    settle_multi_delivery_preparation_supervision,
)
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from tests.service import test_tpe_multi_supervised_training as chain
from tests.service.test_cnn_progress_inspection import _files


def _fault_worker(context, *, stage, mode):
    point = ("tpe_before_delivery_recovery_reservation_commit" if stage == "verification"
             else "tpe_before_delivery_import_settlement")

    class Fault:
        def raise_if_requested(self, current):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(current)
            if current == point:
                if mode == "interrupted":
                    os._exit(95)  # Owned test worker only, leaving partial evidence.
                if mode == "canceled":
                    raise CancellationRequested("vector preparation fault", current)
                raise OSError("vector preparation fault")

    return chain._recovery_stage(replace(context, cancellation_token=Fault()), prepare=stage == "preparation")


def inspect_fault(repository, source_root, target, request, order, budget, *, stage, mode):
    source_files = _files(source_root)
    owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", partial(_fault_worker, stage=stage, mode=mode)))
    with pytest.raises(CancellationRequested if mode == "canceled" else NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=budget["remaining_seconds"], require_parent_death_containment=True).execute(
            runners, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    phase = "interrupted" if mode == "interrupted" else "failed"
    report = inspect_multi_delivery_preparation_settlement(repository, request, order, owner.baseline,
                                                         stage=stage, mode=phase)
    assert report["stage"] == stage and report["reserved_epochs"] == 2
    assert report["stage_seconds_upper_bound"] > 0
    assert report["charged_seconds"] == budget["charged_seconds"] + report["stage_seconds_upper_bound"]
    assert not report["recovery_authorized"] and not report["import_authorized"]
    bill, reused = settle_multi_delivery_preparation_supervision(repository, request, order, owner.baseline,
                                                               stage=stage, mode=phase)
    assert not reused and bill == {**report, "settlement_performed": True}
    assert settle_multi_delivery_preparation_supervision(repository, request, order, owner.baseline,
                                                         stage=stage, mode=phase) == (bill, True)
    partial_files = _files(target / "tpe-delivery-recovery")
    if stage == "preparation":
        assert partial_files and list((target / "tpe-delivery-recovery").rglob("*.pt"))
    canceled = mode == "canceled"
    before = _files(target)
    with pytest.raises(ValueError):
        close_multi_delivery_failure(repository, target.parent, target.name, error="wrong outcome", canceled=not canceled)
    assert _files(target) == before
    final, reused = close_multi_delivery_failure(repository, target.parent, target.name,
                                                error="owned preparation stop", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final["tpe_preparation_settlement"] == bill
    history = inspect_multi_delivery_failure(repository, target.parent, target.name, closed=True, canceled=canceled)
    assert history["stage"] == stage and history["charged_seconds"] == bill["charged_seconds"]
    files = _files(target)
    assert close_multi_delivery_failure(repository, target.parent, target.name,
        error="owned preparation stop", canceled=canceled) == (final, True)
    assert _files(target) == files and _files(source_root) == source_files
    assert _files(target / "tpe-delivery-recovery") == partial_files
    assert "tpe_completion" not in final


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["failed", "canceled", "interrupted"])
def test_actual_vector_preparation_failure_closes(tmp_path, monkeypatch, stage, mode):
    chain.test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, False, "export_failure", preparation_fault=(stage, mode))
    root = next(tmp_path.glob("retry-*"))
    run = ProductionOrderRepository(tmp_path).get_run(root.name)
    assert run["status"] == ("canceled" if mode == "canceled" else "failed")
    assert run["tpe_preparation_settlement"]["stage"] == stage
    assert run["tpe_preparation_settlement"]["phase"] == ("interrupted" if mode == "interrupted" else "failed")
    assert "tpe_completion" not in run


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["failed", "interrupted"])
def test_actual_preparation_failure_recovers_in_new_generation(tmp_path, monkeypatch, stage, mode):
    test_actual_vector_preparation_failure_closes(tmp_path, monkeypatch, stage, mode)
    repository = ProductionOrderRepository(tmp_path)
    source = next(tmp_path.glob("retry-*"))
    bill = repository.get_run(source.name)["tpe_preparation_settlement"]
    originals = (_files(tmp_path / "run"), _files(source))
    chain._inspect_delivery_retry(repository, source, bill)
    target = next(path for path in tmp_path.glob("retry-*") if path != source)
    final = repository.get_run(target.name)
    assert final["status"] == "succeeded" and final["attempt"] == 3
    assert final["tpe_delivery_recovery"]["evidence"]["checkpoint_run_id"] == "run"
    assert final["tpe_finalization"]["reserved_epochs"] == 2
    assert final["tpe_finalization"]["charged_seconds"] >= bill["charged_seconds"]
    assert final["tpe_finalization"]["remaining_seconds"] > 0
    assert (_files(tmp_path / "run"), _files(source)) == originals


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_actual_finalization_failure_recovers_in_fourth_generation(tmp_path, monkeypatch):
    test_actual_third_generation_finalization_failure_closes(tmp_path, monkeypatch)
    repository = ProductionOrderRepository(tmp_path)
    ancestors = [tmp_path / "run"] + list(tmp_path.glob("retry-*"))
    source = next(path for path in ancestors if repository.get_run(path.name)["attempt"] == 3)
    bill = repository.get_run(source.name)["tpe_finalization"]
    original = {path.name: _files(path) for path in ancestors}
    chain._inspect_delivery_retry(repository, source, bill)
    target = next(path for path in tmp_path.glob("retry-*") if path not in ancestors)
    final = repository.get_run(target.name)
    assert final["status"] == "succeeded" and final["attempt"] == 4
    assert final["tpe_delivery_recovery"]["evidence"]["bill_kind"] == "finalization"
    assert final["tpe_finalization"]["charged_seconds"] >= bill["charged_seconds"]
    assert final["tpe_finalization"]["reserved_epochs"] == 2
    assert final["tpe_finalization"]["remaining_seconds"] > 0
    assert {path.name: _files(path) for path in ancestors} == original


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_actual_third_generation_finalization_failure_closes(tmp_path, monkeypatch):
    test_actual_vector_preparation_failure_closes(tmp_path, monkeypatch, "preparation", "failed")
    repository = ProductionOrderRepository(tmp_path)
    source = next(tmp_path.glob("retry-*"))
    bill = repository.get_run(source.name)["tpe_preparation_settlement"]
    originals = (_files(tmp_path / "run"), _files(source))
    chain._inspect_delivery_retry(repository, source, bill, finalization_fault=True)
    target = next(path for path in tmp_path.glob("retry-*") if path != source)
    final = repository.get_run(target.name)
    assert final["status"] == "failed" and final["attempt"] == 3
    assert final["tpe_finalization"]["phase"] == "failed" and "tpe_completion" not in final
    assert final["tpe_publication_settlement"]["phase"] == "published"
    assert final["tpe_finalization"]["charged_seconds"] >= bill["charged_seconds"]
    assert final["tpe_finalization"]["reserved_epochs"] == 2
    assert (_files(tmp_path / "run"), _files(source)) == originals
