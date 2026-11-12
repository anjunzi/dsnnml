"""Registered owned vector candidates; no public admission, delivery or recovery."""

import copy
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import inspect_tpe_attempt
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials, tpe_search_identity
from dsnnml.service.tpe_delivery_reservation import (
    FIELD,
    reserve_multi_tpe_delivery,
    reserve_tpe_delivery,
)
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order
from dsnnml.service.tpe_queue import transition_queued_multi_root
from dsnnml.service.tpe_selection import inspect_tpe_multi_selection
from dsnnml.service.tpe_supervision import (
    MultiTPERegisteredRootStopRecorder,
    inspect_multi_tpe_stopped,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_supervision import prepared
from tests.training.test_tpe_multi_objective_replay import specification


def _train(context):
    root = context.runtime.local_workspace()
    order = json.loads((root / "order.json").read_text())
    plan = prepare_multi_tpe_order(order, root, context.runtime.run_id)
    if context.envelope.to_dict() != plan["context"].envelope.to_dict():
        raise ValueError("worker request differs from multi order")
    result = execute_tpe_cnn_trials(
        replace(plan["context"], cancellation_token=context.cancellation_token), plan["spec"],
        timeout_seconds=plan["timeout_seconds"], max_reserved_epochs=plan["max_reserved_epochs"])
    return NodeExecutionResult(outputs=result["terminal"])


def _fail_training(context):
    class FailFirstBatch:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                raise RuntimeError("injected multi-objective first-batch failure")
    return _train(replace(context, cancellation_token=FailFirstBatch()))


def _export(context):
    import torch

    from dsnnml.service.tpe_delivery_execution import execute_reserved_multi_tpe_delivery

    def forbidden(*args, **kwargs):
        raise AssertionError("delivery retrained")
    torch.optim.Adam.step = forbidden
    root = context.runtime.local_workspace()
    result = execute_reserved_multi_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                               cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _failed_export(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("injected multi-objective ONNX export failure")
    torch.onnx.export = fail
    return _export(context)


def _crashed_export(context):
    import torch

    def crash(*args, **kwargs):
        os._exit(88)  # The owned test child only; no terminal is written.
    torch.onnx.export = crash
    return _export(context)


def _canceled_export(context):
    import torch

    def cancel(*args, **kwargs):
        raise CancellationRequested("injected vector export cancellation", "onnx_export")
    torch.onnx.export = cancel
    return _export(context)


def _uncommitted_export(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, info):
        original(self, connection, info)
        if info.get(FIELD, {}).get("phase") == "exported":
            os._exit(89)  # Roll back this child's transaction after terminal publication.
    ProductionOrderRepository._upsert_run = crash
    return _export(context)


def _publish_delivery(context):
    import torch

    from dsnnml.service.tpe_publication import publish_multi_tpe_delivery

    def forbidden(*args, **kwargs):
        raise AssertionError("publication retrained or exported")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    return publish_multi_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                     cancellation_token=context.cancellation_token)


def _failed_publication(context):
    from dsnnml.service import tpe_publication

    def fail(*args, **kwargs):
        raise OSError("injected multi publication copy failure")
    tpe_publication.shutil.copyfile = fail
    return _publish_delivery(context)


def _canceled_publication(context):
    class CancelSecondFile:
        count = 0

        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_publish":
                self.count += 1
                if self.count == 2:
                    raise CancellationRequested("injected multi publication cancellation", point)
    return _publish_delivery(replace(context, cancellation_token=CancelSecondFile()))


def _crashed_publication(context):
    from dsnnml.service import tpe_publication

    publish = tpe_publication._publish

    def crash(pairs, publication_context):
        publish(pairs[:1], publication_context)
        os._exit(90)  # Owned test child only, leaving one published artifact.
    tpe_publication._publish = crash
    return _publish_delivery(context)


def _uncommitted_publication(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, info):
        original(self, connection, info)
        if info.get("tpe_publication", {}).get("phase") == "published":
            os._exit(91)  # Receipt exists; uncommitted database transaction rolls back.
    ProductionOrderRepository._upsert_run = crash
    return _publish_delivery(context)


def _recovery_stage(context, *, prepare):
    import torch

    from dsnnml.service.tpe_delivery_recovery import (
        prepare_multi_delivery_recovery,
        reserve_multi_delivery_recovery,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("recovery preparation trained or exported")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    source_id = repository.get_run(root.name)["source_job_id"]
    function = prepare_multi_delivery_recovery if prepare else reserve_multi_delivery_recovery
    result = function(repository, root.parent, source_id, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _verify_recovery(context):
    return _recovery_stage(context, prepare=False)


def _import_recovery(context):
    return _recovery_stage(context, prepare=True)


def _export_recovery(context):
    import torch

    from dsnnml.service.tpe_delivery_recovery_execution import execute_multi_delivery_recovery

    def forbidden(*args, **kwargs):
        raise AssertionError("recovery export retrained")
    torch.optim.Adam.step = forbidden
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    source_id = repository.get_run(root.name)["source_job_id"]
    return NodeExecutionResult(outputs=execute_multi_delivery_recovery(
        repository, root.parent, source_id, root.name, cancellation_token=context.cancellation_token))


def _close_delivery_failure(repository, root, bill, *, canceled=False, recovery_fault=None, publication_fault=None,
                            preparation_fault=None):
    from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
    from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure

    before = _files(root)
    proof = inspect_multi_delivery_failure(repository, root.parent, root.name, canceled=canceled)
    assert proof["charged_seconds"] == bill["charged_seconds"]
    assert proof["reserved_epochs"] == bill["reserved_epochs"] == 2
    assert not proof["recovery_authorized"] and _files(root) == before
    with pytest.raises(ValueError):
        close_multi_delivery_failure(repository, root.parent, root.name, error="wrong lifecycle", canceled=not canceled)
    assert repository.get_run(root.name)["status"] == "running"
    assert _files(root) == before
    source, exported = _files(root / "tpe"), _files(root / "tpe-delivery")
    final, reused = close_multi_delivery_failure(repository, root.parent, root.name,
                                                 error="delivery stopped", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    historical = inspect_multi_delivery_failure(repository, root.parent, root.name, canceled=canceled, closed=True)
    for key in ("charged_seconds", "remaining_seconds", "reserved_epochs", "bill_sha256"):
        assert historical[key] == proof[key]
    assert not historical["recovery_authorized"]
    assert _files(root / "tpe") == source and _files(root / "tpe-delivery") == exported
    before = _files(root)
    assert close_multi_delivery_failure(repository, root.parent, root.name,
        error="delivery stopped", canceled=canceled) == (final, True)
    assert _files(root) == before
    if not canceled:
        _inspect_delivery_retry(repository, root, bill, recovery_fault=recovery_fault, publication_fault=publication_fault,
                                preparation_fault=preparation_fault)


def _inspect_delivery_retry(repository, root, bill, *, recovery_fault=None, publication_fault=None, preparation_fault=None,
                            finalization_fault=False):
    from dsnnml.service.tpe_delivery_recovery import (
        inspect_delivery_recovery,
        inspect_multi_delivery_recovery,
    )
    from tests.service.test_tpe_retry_registration import child

    source = repository.get_run_with_order(root.name)
    proposal = child(source, "vector-delivery")
    repository.reserve_retry(source=source, initial_run=proposal)
    target = root.parent / proposal["job_id"]
    target.mkdir()
    (target / "order.json").write_bytes(_bytes(source["order"]))
    # Internal evidence fixture only: manager/queue dispatch is not implemented.
    active = {**proposal, "status": "running"}
    with repository._connect() as connection:
        repository._upsert_run(connection, active)
    (target / "status.json").write_bytes(_bytes(active))
    before = (_files(root), _files(target))
    with pytest.raises(ValueError):
        inspect_delivery_recovery(repository, root.parent, root.name, target.name)
    proof = inspect_multi_delivery_recovery(repository, root.parent, root.name, target.name)
    assert proof["search_run_id"] == source["run"]["root_job_id"]
    checkpoint_id = (bill["source_evidence"]["checkpoint_run_id"]
                     if "tpe_preparation_settlement" in source["run"] else root.name)
    assert proof["checkpoint_run_id"] == checkpoint_id
    assert proof["charged_seconds"] == bill["charged_seconds"]
    assert proof["remaining_seconds"] == bill["remaining_seconds"]
    assert proof["reserved_epochs"] == 2
    assert len(proof["selection"]["selection_values"]) == 2
    assert not proof["recovery_authorized"] and not proof["training_performed"]
    assert (_files(root), _files(target)) == before
    field = ("tpe_finalization" if "tpe_finalization" in source["run"] else
             "tpe_publication_settlement" if "tpe_publication_settlement" in source["run"] else
             "tpe_preparation_settlement" if "tpe_preparation_settlement" in source["run"] else
             "tpe_recovery_export_settlement" if "tpe_delivery_recovery" in source["run"] else "tpe_export_settlement")
    forged = copy.deepcopy(source["run"])
    forged[field]["charged_seconds"] += 1
    with repository._connect() as connection:
        repository._upsert_run(connection, forged)
    try:
        with pytest.raises(ValueError):
            inspect_multi_delivery_recovery(repository, root.parent, root.name, target.name)
        assert (_files(root), _files(target)) == before
    finally:
        with repository._connect() as connection:
            repository._upsert_run(connection, source["run"])
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        MultiTPEDeliveryPreparationStopRecorder,
        inspect_multi_delivery_preparation_settlement,
        seal_multi_delivery_preparation_success,
    )
    from dsnnml.service.tpe_delivery_recovery import reserve_multi_delivery_recovery

    context = prepare_multi_tpe_order(source["order"], target, target.name)["context"]
    request = NodeExecutionRequest(f"{target.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)

    def supervised(stage, budget, worker):
        owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, source["order"], stage=stage)
        runners = NodeRunnerRegistry()
        runners.register(FunctionNodeRunner("CNNFieldEncoder", worker))
        result = NodeProcessExecutor(timeout_seconds=budget, require_parent_death_containment=True).execute(
            runners, request, before_process_start=owner.arm, on_process_stopped=owner.record).outputs
        report = inspect_multi_delivery_preparation_settlement(repository, request, source["order"], owner.baseline,
                                                               stage=stage, mode="complete")
        assert report["stage_seconds_upper_bound"] >= result[stage + "_elapsed_seconds"]
        assert report["reserved_epochs"] == 2 and not report["recovery_authorized"]
        sealed, reused = seal_multi_delivery_preparation_success(repository, request, source["order"], owner.baseline,
                                                                 stage=stage)
        assert not reused and sealed["report"] == {**report, "settlement_performed": True}
        assert seal_multi_delivery_preparation_success(repository, request, source["order"], owner.baseline,
                                                       stage=stage) == (sealed, True)
        return result, sealed["report"]

    if preparation_fault and preparation_fault[0] == "verification":
        from tests.service.test_tpe_multi_preparation_cpu import inspect_fault

        inspect_fault(repository, root, target, request, source["order"], proof,
                      stage="verification", mode=preparation_fault[1])
        return
    reserved, verification_bill = supervised("verification", proof["remaining_seconds"], _verify_recovery)
    assert reserved["phase"] == "reserved" and not reserved["recovery_authorized"]
    assert reserved["evidence"] == proof and reserved["reserved_epochs"] == 2
    assert reserved["verification_elapsed_seconds"] > 0
    assert reserved["charged_seconds"] == proof["charged_seconds"] + reserved["verification_elapsed_seconds"]
    assert reserved["remaining_seconds"] == proof["remaining_seconds"] - reserved["verification_elapsed_seconds"]
    before = (_files(root), _files(target))
    with pytest.raises(OrderConflictError):
        reserve_multi_delivery_recovery(repository, root.parent, root.name, target.name)
    assert (_files(root), _files(target)) == before
    assert repository.get_run_with_order(root.name) == source
    from dsnnml.service.tpe_delivery_recovery import (
        load_prepared_multi_delivery_recovery,
        prepare_multi_delivery_recovery,
    )

    source_bytes = _files(root)
    if preparation_fault and preparation_fault[0] == "preparation":
        from tests.service.test_tpe_multi_preparation_cpu import inspect_fault

        inspect_fault(repository, root, target, request, source["order"], verification_bill,
                      stage="preparation", mode=preparation_fault[1])
        return
    imported, import_bill = supervised("preparation", verification_bill["remaining_seconds"], _import_recovery)
    assert imported["phase"] == "prepared" and not imported["recovery_authorized"]
    assert imported["imported_checkpoint"]["import_verified"]
    assert imported["imported_checkpoint"]["checkpoint"] == proof["selection"]["selected_receipt"]["checkpoint"]
    assert imported["reserved_epochs"] == 2
    assert imported["charged_seconds"] == verification_bill["charged_seconds"] + imported["preparation_elapsed_seconds"]
    assert imported["remaining_seconds"] == verification_bill["remaining_seconds"] - imported["preparation_elapsed_seconds"]
    assert import_bill["charged_seconds"] == verification_bill["charged_seconds"] + import_bill["stage_seconds_upper_bound"]
    assert _files(root) == source_bytes
    before = (_files(root), _files(target))
    assert load_prepared_multi_delivery_recovery(repository, root.parent, root.name, target.name) == imported
    with pytest.raises(OrderConflictError):
        prepare_multi_delivery_recovery(repository, root.parent, root.name, target.name)
    assert (_files(root), _files(target)) == before
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        load_multi_delivery_preparation_budget,
    )

    assert load_multi_delivery_preparation_budget(repository, request, source["order"], imported) == import_bill
    assert (_files(root), _files(target)) == before
    current = repository.get_run(target.name)
    for fault in ("missing_seal", "cost"):
        changed = copy.deepcopy(current)
        if fault == "missing_seal":
            del changed["tpe_preparation_success"]["preparation"]
        else:
            changed["tpe_preparation_success"]["preparation"]["report"]["charged_seconds"] += 1
        with repository._connect() as connection:
            repository._upsert_run(connection, changed)
        try:
            with pytest.raises(ValueError):
                load_multi_delivery_preparation_budget(repository, request, source["order"], imported)
            assert (_files(root), _files(target)) == before
        finally:
            with repository._connect() as connection:
                repository._upsert_run(connection, current)
    from dsnnml.service.tpe_delivery_recovery import load_multi_delivery_execution_prepared
    from dsnnml.service.tpe_delivery_recovery_execution import (
        execute_delivery_recovery,
        execute_multi_delivery_recovery,
    )
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        MultiTPERecoveryExportStopRecorder,
        inspect_multi_recovery_export_stopped,
    )

    with pytest.raises(ValueError):
        execute_delivery_recovery(repository, root.parent, root.name, target.name)
    if recovery_fault is not None:
        _inspect_failed_recovery_export(repository, root, target, request, source, imported, import_bill,
                                        recovery_fault)
        return
    owner = MultiTPERecoveryExportStopRecorder(repository, request, source["order"], imported)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", _export_recovery))
    output = NodeProcessExecutor(timeout_seconds=import_bill["remaining_seconds"],
        require_parent_death_containment=True).execute(runners, request,
            before_process_start=owner.arm, on_process_stopped=owner.record).outputs
    stopped = inspect_multi_recovery_export_stopped(request, source["order"], imported)
    assert stopped["exitcode"] == 0 and not stopped["timed_out"]
    terminal = output["terminal"]
    assert terminal["phase"] == "exported" and terminal["reserved_epochs"] == 2
    assert terminal["charged_seconds"] == import_bill["charged_seconds"] + terminal["execution_elapsed_seconds"]
    assert stopped["elapsed_seconds_upper_bound"] >= terminal["execution_elapsed_seconds"]
    assert not terminal["publication_authorized"] and not output["publication_performed"]
    assert repository.get_run(target.name)["status"] == "running"
    assert _files(root) == source_bytes
    before = (_files(root), _files(target))
    assert load_multi_delivery_execution_prepared(repository, root.parent, root.name, target.name) == imported
    assert load_multi_delivery_preparation_budget(repository, request, source["order"], imported) == import_bill
    assert (_files(root), _files(target)) == before
    for name in ("base_card", "report"):
        hpo = json.loads(Path(output["artifacts"][name]).read_text())["training"]["hpo"]
        assert hpo["strategy"] == "finite_tpe_multi_objective"
        for key in ("selection_values", "pareto_trials", "selection"):
            assert hpo[key] == proof["selection"][key]
    with pytest.raises(OrderConflictError):
        execute_multi_delivery_recovery(repository, root.parent, root.name, target.name)
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        inspect_multi_recovery_export_settlement,
        settle_multi_recovery_export_supervision,
    )

    for mode in ("interrupted", "uncommitted"):
        with pytest.raises(ValueError):
            settle_multi_recovery_export_supervision(repository, request, source["order"], mode=mode)
        assert "tpe_recovery_export_settlement" not in repository.get_run(target.name)
    _reject_recovery_report(repository, request, source["order"], target, output)
    before = (_files(root), _files(target))
    bill = inspect_multi_recovery_export_settlement(repository, request, source["order"])
    assert bill["charged_seconds"] == import_bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert bill["reserved_epochs"] == 2 and not bill["publication_authorized"]
    assert (_files(root), _files(target)) == before
    settled, reused = settle_multi_recovery_export_supervision(repository, request, source["order"])
    assert not reused and settled == {**bill, "settlement_performed": True}
    assert settle_multi_recovery_export_supervision(repository, request, source["order"]) == (settled, True)
    assert repository.get_run(target.name)["status"] == "running"
    assert (_files(root), _files(target)) == before
    _publish_recovered(repository, root, target, request, source["order"], settled, proof["selection"],
                       fault=publication_fault, finalization_fault=finalization_fault)


def _publish_recovered(repository, source_root, root, request, order, export_bill, selection, *, fault=None,
                       finalization_fault=False):
    from dsnnml.service.tpe_publication import (
        MultiTPEPublicationStopRecorder,
        inspect_multi_publication_stopped,
        load_published_multi_tpe_delivery,
        publish_multi_tpe_delivery,
        settle_multi_publication_supervision,
    )

    if fault is not None:
        _failed_recovery_publication(repository, source_root, root, request, order, export_bill, fault)
        return
    source_files = _files(source_root)
    recovery_files = _files(root / "tpe-delivery-recovery")
    owner = MultiTPEPublicationStopRecorder(repository, request, order, export_bill)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", _publish_delivery))
    result = NodeProcessExecutor(timeout_seconds=export_bill["remaining_seconds"],
        require_parent_death_containment=True).execute(runners, request,
            before_process_start=owner.arm, on_process_stopped=owner.record)
    stop = inspect_multi_publication_stopped(repository, request, order)
    assert stop["exitcode"] == 0 and not stop["timed_out"]
    assert result.outputs["summary"]["hpo"]["selection_values"] == selection["selection_values"]
    loaded = load_published_multi_tpe_delivery(repository, root.parent, root.name)
    assert loaded.outputs == result.outputs and loaded.artifacts == result.artifacts
    bill, reused = settle_multi_publication_supervision(repository, request, order)
    assert not reused and bill["phase"] == "published"
    assert bill["charged_seconds"] == export_bill["charged_seconds"] + stop["elapsed_seconds_upper_bound"]
    assert bill["reserved_epochs"] == 2 and not bill["run_success_authorized"]
    assert settle_multi_publication_supervision(repository, request, order) == (bill, True)
    assert repository.get_run(root.name)["status"] == "running"
    assert _files(source_root) == source_files and _files(root / "tpe-delivery-recovery") == recovery_files
    with pytest.raises(OrderConflictError):
        publish_multi_tpe_delivery(repository, root.parent, root.name)
    path = Path(result.artifacts["model"])
    original = path.read_bytes()
    try:
        path.write_bytes(b"tampered recovered publication")
        before = _files(root)
        with pytest.raises(ValueError, match="artifact bytes"):
            load_published_multi_tpe_delivery(repository, root.parent, root.name)
        assert _files(root) == before
    finally:
        path.write_bytes(original)
    from dsnnml.service.tpe_completion import (
        close_multi_tpe_finalization_failure,
        complete_multi_tpe_run,
        load_completed_multi_tpe_run,
    )

    if finalization_fault:
        class FailAfterFinalProof:
            def raise_if_requested(self, point):
                if point == "tpe_completion_evidence_checked":
                    raise OSError("injected descendant finalization failure")
        with pytest.raises(OSError, match="descendant finalization failure"):
            complete_multi_tpe_run(repository, root.parent, root.name, cancellation_token=FailAfterFinalProof())
        cost = repository.get_run(root.name)["tpe_finalization"]
        assert cost["phase"] == "failed" and cost["partial_files"]
        assert cost["charged_seconds"] >= bill["charged_seconds"] and cost["reserved_epochs"] == 2
        partial = _files(root / "tpe-completion")
        final, reused = close_multi_tpe_finalization_failure(
            repository, root.parent, root.name, error="descendant final proof failure")
        assert not reused and final["status"] == "failed" and final["tpe_finalization"] == cost
        assert close_multi_tpe_finalization_failure(
            repository, root.parent, root.name, error="descendant final proof failure") == (final, True)
        assert _files(root / "tpe-completion") == partial and _files(source_root) == source_files
        return

    final, reused = complete_multi_tpe_run(repository, root.parent, root.name)
    assert not reused and final["status"] == "succeeded"
    assert final["tpe_finalization"]["reserved_epochs"] == 2
    assert final["tpe_finalization"]["charged_seconds"] == bill["charged_seconds"] + final["tpe_finalization"]["elapsed_seconds"]
    before = (_files(source_root), _files(root))
    assert load_completed_multi_tpe_run(repository, root.parent, root.name)["run"] == final
    assert complete_multi_tpe_run(repository, root.parent, root.name) == (final, True)
    assert (_files(source_root), _files(root)) == before
    entry = root / "tpe-completion/entry.json"
    entry_raw = entry.read_bytes()
    try:
        entry.write_bytes(b"tampered completed recovery")
        with pytest.raises(ValueError):
            load_completed_multi_tpe_run(repository, root.parent, root.name)
        with pytest.raises(ValueError):
            load_published_multi_tpe_delivery(repository, root.parent, root.name)
    finally:
        entry.write_bytes(entry_raw)


def _reject_recovery_report(repository, request, order, root, output):
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        inspect_multi_recovery_export_settlement,
    )

    report = Path(output["artifacts"]["report"])
    terminal = root / "tpe-delivery-recovery/execution-terminal.json"
    report_raw, terminal_raw = report.read_bytes(), terminal.read_bytes()
    original = repository.get_run(root.name)
    try:
        changed = json.loads(report_raw)
        changed["training"]["hpo"]["selection"]["priority"].reverse()
        report.write_bytes(_bytes(changed))
        manifest = json.loads(terminal_raw)
        manifest["artifacts"]["report"]["sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
        terminal.write_bytes(_bytes(manifest))
        forged = copy.deepcopy(original)
        forged["tpe_delivery_recovery"]["artifacts"] = manifest["artifacts"]
        with repository._connect() as connection:
            repository._upsert_run(connection, forged)
        files = _files(root)
        with pytest.raises(ValueError, match="multi-objective report"):
            inspect_multi_recovery_export_settlement(repository, request, order)
        assert _files(root) == files and repository.get_run(root.name) == forged
    finally:
        report.write_bytes(report_raw)
        terminal.write_bytes(terminal_raw)
        with repository._connect() as connection:
            repository._upsert_run(connection, original)


def _failed_recovery_publication(repository, source_root, root, request, order, export_bill, mode):
    from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
    from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
    from dsnnml.service.tpe_publication import (
        MultiTPEPublicationStopRecorder,
        inspect_multi_publication_stopped,
        publish_multi_tpe_delivery,
        settle_multi_publication_supervision,
    )

    workers = {"failed": _failed_publication, "canceled": _canceled_publication,
               "interrupted": _crashed_publication, "uncommitted": _uncommitted_publication}
    source_files, export_files = _files(source_root), _files(root / "tpe-delivery-recovery")
    owner = MultiTPEPublicationStopRecorder(repository, request, order, export_bill)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", workers[mode]))
    with pytest.raises(CancellationRequested if mode == "canceled" else NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=export_bill["remaining_seconds"],
            require_parent_death_containment=True).execute(runners, request,
                before_process_start=owner.arm, on_process_stopped=owner.record)
    stop = inspect_multi_publication_stopped(repository, request, order)
    assert stop["exitcode"] == {"interrupted": 90, "uncommitted": 91}.get(mode, 0)
    with pytest.raises((ValueError, OSError)):
        settle_multi_publication_supervision(repository, request, order)
    bill, reused = settle_multi_publication_supervision(repository, request, order, mode=mode)
    assert not reused and bill["phase"] == ("commit_uncertain" if mode == "uncommitted" else mode)
    assert bill["charged_seconds"] == stop["charged_seconds"]
    assert bill["reserved_epochs"] == 2 and not bill["run_success_authorized"]
    assert settle_multi_publication_supervision(repository, request, order, mode=mode) == (bill, True)
    with pytest.raises(OrderConflictError):
        publish_multi_tpe_delivery(repository, root.parent, root.name)
    if mode in {"interrupted", "uncommitted"}:
        assert (root / "onnx/blackbox_step.onnx").is_file()
    assert (root / "tpe-publication.json").exists() is (mode == "uncommitted")
    partial = _files(root / "onnx")
    canceled = mode == "canceled"
    final, reused = close_multi_delivery_failure(repository, root.parent, root.name,
                                                 error="recovery publication stopped", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final["tpe_publication_settlement"] == bill
    proof = inspect_multi_delivery_failure(repository, root.parent, root.name, closed=True, canceled=canceled)
    assert proof["charged_seconds"] == bill["charged_seconds"] and proof["reserved_epochs"] == 2
    before = _files(root)
    assert close_multi_delivery_failure(repository, root.parent, root.name,
        error="recovery publication stopped", canceled=canceled) == (final, True)
    assert _files(root) == before and _files(root / "onnx") == partial
    assert _files(source_root) == source_files and _files(root / "tpe-delivery-recovery") == export_files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("mode", ["failed", "canceled", "interrupted", "uncommitted"])
def test_actual_multi_recovery_publication_failures(tmp_path, monkeypatch, mode):
    test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, False, "export_failure", recovery_publication_fault=mode)
    _assert_recovery_fault_observed(tmp_path, mode, publication=True)


def _failed_recovery_export(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("injected recovery export failure")
    torch.onnx.export = fail
    return _export_recovery(context)


def _canceled_recovery_export(context):
    import torch

    def cancel(*args, **kwargs):
        raise CancellationRequested("injected recovery export cancellation", "onnx_export")
    torch.onnx.export = cancel
    return _export_recovery(context)


def _crashed_recovery_export(context):
    import torch

    def crash(*args, **kwargs):
        os._exit(93)
    torch.onnx.export = crash
    return _export_recovery(context)


def _uncommitted_recovery_export(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, info):
        original(self, connection, info)
        if info.get("tpe_delivery_recovery", {}).get("phase") == "exported":
            os._exit(94)
    ProductionOrderRepository._upsert_run = crash
    return _export_recovery(context)


def _inspect_failed_recovery_export(repository, root, target, request, source, imported, import_bill, fault):
    from dsnnml.service.tpe_delivery_recovery_execution import execute_multi_delivery_recovery
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        MultiTPERecoveryExportStopRecorder,
        inspect_multi_recovery_export_stopped,
        settle_multi_recovery_export_supervision,
    )

    workers = {"failed": _failed_recovery_export, "canceled": _canceled_recovery_export,
               "interrupted": _crashed_recovery_export, "uncommitted": _uncommitted_recovery_export}
    owner = MultiTPERecoveryExportStopRecorder(repository, request, source["order"], imported)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", workers[fault]))
    source_bytes = _files(root)
    checkpoint_root = target / imported["target_trial"] / "checkpoints"
    checkpoint_files = _files(checkpoint_root)
    assert list(checkpoint_root.rglob("*.pt"))
    with pytest.raises(CancellationRequested if fault == "canceled" else NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=import_bill["remaining_seconds"],
            require_parent_death_containment=True).execute(runners, request,
                before_process_start=owner.arm, on_process_stopped=owner.record)
    stopped = inspect_multi_recovery_export_stopped(request, source["order"], imported)
    assert stopped["exitcode"] == {"failed": 0, "canceled": 0, "interrupted": 93, "uncommitted": 94}[fault]
    before = (_files(root), _files(target))
    assert before[0] == source_bytes
    assert _files(checkpoint_root) == checkpoint_files
    mode = fault if fault in {"interrupted", "uncommitted"} else "complete"
    for wrong_mode in {"complete", "interrupted", "uncommitted"} - {mode}:
        # A killed worker has no terminal receipt; complete/uncommitted readers
        # reject that absent evidence with FileNotFoundError (an OSError).
        with pytest.raises((ValueError, OSError)):
            settle_multi_recovery_export_supervision(repository, request, source["order"], mode=wrong_mode)
        assert "tpe_recovery_export_settlement" not in repository.get_run(target.name)
    bill, reused = settle_multi_recovery_export_supervision(repository, request, source["order"], mode=mode)
    assert not reused
    assert bill["phase"] == ("commit_uncertain" if fault == "uncommitted" else fault)
    assert bill["charged_seconds"] == import_bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert bill["remaining_seconds"] == max(0., import_bill["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
    assert bill["reserved_epochs"] == 2 and not bill["publication_authorized"]
    assert settle_multi_recovery_export_supervision(repository, request, source["order"], mode=mode) == (bill, True)
    assert (_files(root), _files(target)) == before
    assert repository.get_run(target.name)["status"] == "running"
    with pytest.raises(OrderConflictError):
        execute_multi_delivery_recovery(repository, root.parent, root.name, target.name)
    from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
    from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure

    canceled = fault == "canceled"
    proof = inspect_multi_delivery_failure(repository, target.parent, target.name, canceled=canceled)
    assert proof["charged_seconds"] == bill["charged_seconds"] and proof["reserved_epochs"] == 2
    stop_path = target / "tpe-recovery-export-exit.json"
    stop_raw = stop_path.read_bytes()
    try:
        stop_path.write_bytes(b"tampered stopped worker")
        with pytest.raises(ValueError):
            close_multi_delivery_failure(repository, target.parent, target.name,
                error="recovery export stopped", canceled=canceled)
        assert repository.get_run(target.name)["status"] == "running"
    finally:
        stop_path.write_bytes(stop_raw)
    partial = _files(target / "tpe-delivery-recovery")
    final, reused = close_multi_delivery_failure(repository, target.parent, target.name,
        error="recovery export stopped", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final["tpe_recovery_export_settlement"] == bill
    assert _files(root) == source_bytes and _files(target / "tpe-delivery-recovery") == partial
    closed = inspect_multi_delivery_failure(repository, target.parent, target.name, canceled=canceled, closed=True)
    assert closed["charged_seconds"] == bill["charged_seconds"] and not closed["recovery_authorized"]
    before = _files(target)
    assert close_multi_delivery_failure(repository, target.parent, target.name,
        error="recovery export stopped", canceled=canceled) == (final, True)
    assert _files(target) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("fault", ["failed", "canceled", "interrupted", "uncommitted"])
def test_actual_multi_recovery_export_failures(tmp_path, monkeypatch, fault):
    test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, False, "export_failure", recovery_fault=fault)
    _assert_recovery_fault_observed(tmp_path, fault, publication=False)


def _assert_recovery_fault_observed(root, mode, *, publication):
    """Independent outer assertion: a successful fallback is never fault coverage."""
    target = next(root.glob("retry-*"))
    run = ProductionOrderRepository(root).get_run(target.name)
    field = "tpe_publication_settlement" if publication else "tpe_recovery_export_settlement"
    assert run["status"] == ("canceled" if mode == "canceled" else "failed")
    assert run[field]["phase"] == ("commit_uncertain" if mode == "uncommitted" else mode)
    assert "tpe_completion" not in run


def _reject_tampered_export(repository, root, request, order, exported):
    from dsnnml.service.tpe_export_supervision import inspect_multi_export_settlement

    authority = repository.get_run("run")
    for name in ("model", "checkpoint", "report", "base_card"):
        path = Path(exported["artifacts"][name])
        original = path.read_bytes()
        try:
            path.write_bytes(b"tampered")
            before = _files(root)
            with pytest.raises(ValueError, match="artifact bytes"):
                inspect_multi_export_settlement(repository, request, order)
            assert _files(root) == before and repository.get_run("run") == authority
        finally:
            path.write_bytes(original)
    # Even a self-consistent new artifact hash cannot rewrite the predeclared decision.
    report_path = Path(exported["artifacts"]["report"])
    terminal_path = root / "tpe-delivery/terminal.json"
    report_raw, terminal_raw = report_path.read_bytes(), terminal_path.read_bytes()
    try:
        report = json.loads(report_raw)
        report["training"]["hpo"]["selection"]["priority"].reverse()
        changed = _bytes(report)
        report_path.write_bytes(changed)
        terminal = json.loads(terminal_raw)
        terminal["artifacts"]["report"]["sha256"] = hashlib.sha256(changed).hexdigest()
        terminal_path.write_bytes(_bytes(terminal))
        forged = copy.deepcopy(authority)
        forged[FIELD]["artifacts"] = terminal["artifacts"]
        with repository._connect() as connection:
            repository._upsert_run(connection, forged)
        before = _files(root)
        with pytest.raises(ValueError, match="multi-objective report"):
            inspect_multi_export_settlement(repository, request, order)
        assert _files(root) == before and repository.get_run("run") == forged
    finally:
        report_path.write_bytes(report_raw)
        terminal_path.write_bytes(terminal_raw)
        with repository._connect() as connection:
            repository._upsert_run(connection, authority)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned candidate process")
@pytest.mark.parametrize("failure,delivery_fault", [
    (False, None), (True, None), (False, "missing_stop"), (False, "export_failure"),
    (False, "export_crash"), (False, "export_uncommitted"), (False, "export_canceled"),
    (False, "publication_failed"), (False, "publication_canceled"),
    (False, "publication_interrupted"), (False, "publication_uncommitted"),
    (False, "finalization_failed"),
])
def test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, failure, delivery_fault, *, recovery_fault=None, recovery_publication_fault=None,
        preparation_fault=None):
    order, _, root = prepared(tmp_path, candidates=2)
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["epochs"] = 1
    parameters["channels"] = [2]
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
    transition = transition_queued_multi_root(repository, tmp_path, "run", start=True)
    assert transition["dispatch_authorized"]
    recorder = MultiTPERegisteredRootStopRecorder(repository, request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _fail_training if failure else _train))

    def execute():
        return NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)

    if failure:
        with pytest.raises(NodeExecutionError):
            execute()
    else:
        result = execute()
    stopped = inspect_multi_tpe_stopped(request, order)
    identity, _ = tpe_search_identity(context, plan["spec"], plan["timeout_seconds"], plan["max_reserved_epochs"])
    attempt = inspect_tpe_attempt(root / "tpe", identity, "run")
    journal = TPEProposalJournal(root / "tpe/journal", identity).read()
    assert repository.get_run("run") == transition["run"]  # Stopping is not final lifecycle settlement.
    assert stopped["exitcode"] == 0 and not stopped["recovery_authorized"]
    assert stopped["elapsed_seconds_upper_bound"] >= attempt["charged_seconds"]
    assert attempt["evidence_status"] == "verified"
    if failure:
        assert attempt["phase"] == "failed"
        assert journal["state"]["epoch_budget"]["reserved"] == 1
        assert not journal["state"]["receipts"]
        before = _files(root)
        _forbid_writes(monkeypatch)
        with pytest.raises(ValueError, match="complete search"):
            inspect_tpe_multi_selection(context, plan["spec"], expected_journal_sha256=journal["sha256"],
                timeout_seconds=plan["timeout_seconds"], max_reserved_epochs=plan["max_reserved_epochs"])
        assert _files(root) == before
        from dsnnml.service.tpe_failure import inspect_multi_root_training_failure
        from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure

        proof = inspect_multi_root_training_failure(repository, tmp_path, "run")
        assert proof["reserved_epochs"] == 1 and not proof["recovery_authorized"]
        assert proof["charged_seconds"] == stopped["elapsed_seconds_upper_bound"]
        for wrong_mode in ("canceled", "interrupted"):
            with pytest.raises((ValueError, OSError)):
                close_multi_root_training_failure(repository, tmp_path, "run", error="bad mode", mode=wrong_mode)
            assert repository.get_run("run")["status"] == "running"
        source_files = _files(root / "tpe")
        final, reused = close_multi_root_training_failure(repository, tmp_path, "run", error="training failed")
        assert not reused and final["status"] == "failed"
        closed = inspect_multi_root_training_failure(repository, tmp_path, "run", closed=True)
        assert closed["charged_seconds"] == proof["charged_seconds"]
        assert closed["reserved_epochs"] == proof["reserved_epochs"] and not closed["recovery_authorized"]
        assert _files(root / "tpe") == source_files
        before = _files(root)
        assert close_multi_root_training_failure(
            repository, tmp_path, "run", error="training failed") == (final, True)
        assert _files(root) == before
        return
    assert result.outputs["phase"] == "trials_completed"
    assert journal["state"]["epoch_budget"]["reserved"] == 2
    assert len(journal["state"]["receipts"]) == 2
    assert all(isinstance(event["value"], list) for event in journal["state"]["history"]
               if event["kind"] == "completed")
    assert not list(root.rglob("*.onnx"))
    before = _files(root)
    _forbid_writes(monkeypatch)
    selection = inspect_tpe_multi_selection(context, plan["spec"], expected_journal_sha256=journal["sha256"],
        timeout_seconds=plan["timeout_seconds"], max_reserved_epochs=plan["max_reserved_epochs"])
    assert selection["numerical_evidence_verified"] and not selection["delivery_authorized"]
    assert not selection["training_performed"] and not selection["test_used_for_selection"]
    assert len(selection["verified_trials"]) == 2
    assert _files(root) == before
    with pytest.raises(ValueError):
        reserve_tpe_delivery(repository, tmp_path, "run")
    assert FIELD not in repository.get_run("run")
    if delivery_fault == "missing_stop":
        (root / "tpe-supervised-exit.json").unlink()
        before = _files(root)
        with pytest.raises((ValueError, OSError)):
            reserve_multi_tpe_delivery(repository, tmp_path, "run")
        assert repository.get_run("run")[FIELD]["phase"] == "verification_failed"
    else:
        reserved = reserve_multi_tpe_delivery(repository, tmp_path, "run")
        assert reserved["phase"] == "reserved" and not reserved["delivery_authorized"]
        assert reserved["selection"]["selected_trial"] == selection["selected_trial"]
        assert reserved["charged_seconds"] == pytest.approx(
            stopped["elapsed_seconds_upper_bound"] + reserved["verification_elapsed_seconds"])
        assert reserved["remaining_seconds"] == pytest.approx(plan["timeout_seconds"] - reserved["charged_seconds"])
        assert reserved["reserved_epochs"] == 2
    with pytest.raises(OrderConflictError, match="already consumed"):
        reserve_multi_tpe_delivery(repository, tmp_path, "run")
    assert _files(root) == before
    if delivery_fault != "missing_stop":
        import torch

        from dsnnml.service.tpe_delivery_execution import (
            execute_reserved_multi_tpe_delivery,
            execute_reserved_tpe_delivery,
        )
        from dsnnml.service.tpe_export_supervision import (
            MultiTPEExportStopRecorder,
            inspect_export_stopped,
            inspect_multi_export_stopped,
            load_multi_export_reservation,
            settle_multi_export_supervision,
        )
        monkeypatch.undo()  # Export may write its own outputs; optimizer updates remain forbidden.
        monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("delivery retrained"))
        with pytest.raises(OrderConflictError):
            execute_reserved_tpe_delivery(repository, tmp_path, "run")
        assert repository.get_run("run")[FIELD]["phase"] == "reserved"
        source_files = _files(root / "tpe")
        export_owner = MultiTPEExportStopRecorder(repository, request, order, reserved)
        exporters = NodeRunnerRegistry()
        workers = {"export_failure": _failed_export, "export_crash": _crashed_export, "export_canceled": _canceled_export,
                   "export_uncommitted": _uncommitted_export}
        exporters.register(FunctionNodeRunner("CNNFieldEncoder", workers.get(delivery_fault, _export)))

        def run_export():
            return NodeProcessExecutor(timeout_seconds=reserved["remaining_seconds"],
                require_parent_death_containment=True).execute(exporters, request,
                    before_process_start=export_owner.arm, on_process_stopped=export_owner.record).outputs

        if delivery_fault in workers:
            with pytest.raises(CancellationRequested if delivery_fault == "export_canceled" else NodeExecutionError):
                run_export()
            stopped_export = inspect_multi_export_stopped(request, order, reserved)
            modes = {"interrupted": delivery_fault == "export_crash",
                     "uncommitted": delivery_fault == "export_uncommitted"}
            if delivery_fault in {"export_crash", "export_uncommitted"}:
                with pytest.raises((ValueError, OSError)):
                    settle_multi_export_supervision(repository, request, order)
                assert "tpe_export_settlement" not in repository.get_run("run")
            settled, reused = settle_multi_export_supervision(repository, request, order, **modes)
            expected_phase = {"export_failure": "failed", "export_crash": "interrupted", "export_canceled": "canceled",
                              "export_uncommitted": "commit_uncertain"}[delivery_fault]
            assert not reused and settled["phase"] == expected_phase
            assert stopped_export["exitcode"] == {"export_failure": 0, "export_crash": 88, "export_canceled": 0,
                                                 "export_uncommitted": 89}[delivery_fault]
            assert settled["charged_seconds"] == pytest.approx(
                reserved["charged_seconds"] + stopped_export["elapsed_seconds_upper_bound"])
            assert settled["reserved_epochs"] == 2 and not settled["publication_authorized"]
            if delivery_fault == "export_uncommitted":
                assert settled["terminal_phase"] == "exported" and settled["artifacts"]
            else:
                assert not settled["artifacts"]
            assert _files(root / "tpe") == source_files
            assert list((root / "tpe-delivery").rglob("*.pt"))  # Partial imported weights retained.
            assert repository.get_run("run")["status"] == "running"
            assert settle_multi_export_supervision(repository, request, order, **modes) == (settled, True)
            with pytest.raises(OrderConflictError):
                execute_reserved_multi_tpe_delivery(repository, tmp_path, "run")
            _close_delivery_failure(repository, root, settled, canceled=delivery_fault == "export_canceled",
                                    recovery_fault=recovery_fault, publication_fault=recovery_publication_fault,
                                    preparation_fault=preparation_fault)
            return
        exported = run_export()
        terminal = exported["terminal"]
        stopped_export = inspect_multi_export_stopped(request, order, reserved)
        assert stopped_export["exitcode"] == 0 and not stopped_export["timed_out"]
        assert not stopped_export["publication_authorized"]
        assert stopped_export["elapsed_seconds_upper_bound"] >= terminal["execution_elapsed_seconds"]
        assert load_multi_export_reservation(repository, request, order) == reserved
        with pytest.raises(ValueError):
            inspect_export_stopped(request, order, reserved)
        assert terminal["phase"] == "exported" and not terminal["publication_authorized"]
        assert terminal["charged_seconds"] == pytest.approx(
            reserved["charged_seconds"] + terminal["execution_elapsed_seconds"])
        assert terminal["reserved_epochs"] == 2
        assert repository.get_run("run")["status"] == "running"
        assert _files(root / "tpe") == source_files
        for name in ("base_card", "report"):
            report = json.loads(Path(exported["artifacts"][name]).read_text(encoding="utf-8"))
            hpo = report["training"]["hpo"]
            assert hpo["strategy"] == "finite_tpe_multi_objective"
            assert hpo["selection_values"] == selection["selection_values"]
            assert hpo["pareto_trials"] == selection["pareto_trials"]
            assert not hpo["test_used_for_selection"]
        _reject_tampered_export(repository, root, request, order, exported)
        settled, reused = settle_multi_export_supervision(repository, request, order)
        assert not reused and settled["phase"] == "exported"
        assert settled["charged_seconds"] == pytest.approx(
            reserved["charged_seconds"] + stopped_export["elapsed_seconds_upper_bound"])
        assert not settled["publication_authorized"] and settled["reserved_epochs"] == 2
        assert settle_multi_export_supervision(repository, request, order) == (settled, True)
        assert repository.get_run("run")["status"] == "running"
        with pytest.raises(OrderConflictError):
            execute_reserved_multi_tpe_delivery(repository, tmp_path, "run")
        from dsnnml.service.tpe_publication import (
            MultiTPEPublicationStopRecorder,
            inspect_multi_publication_stopped,
            inspect_publication_stopped,
            load_published_multi_tpe_delivery,
            load_published_tpe_delivery,
            publish_multi_tpe_delivery,
            publish_tpe_delivery,
            settle_multi_publication_supervision,
        )
        _forbid_writes(monkeypatch)  # Publication may copy files, never train/export/checkpoint again.
        source_files = _files(root / "tpe-delivery")
        with pytest.raises(ValueError):
            publish_tpe_delivery(repository, tmp_path, "run")
        assert "tpe_publication" not in repository.get_run("run")
        publisher = MultiTPEPublicationStopRecorder(repository, request, order, settled)
        publishers = NodeRunnerRegistry()
        publication_workers = {"publication_failed": _failed_publication,
                               "publication_canceled": _canceled_publication,
                               "publication_interrupted": _crashed_publication,
                               "publication_uncommitted": _uncommitted_publication}
        publishers.register(FunctionNodeRunner("CNNFieldEncoder",
                                               publication_workers.get(delivery_fault, _publish_delivery)))

        def run_publication():
            return NodeProcessExecutor(timeout_seconds=settled["remaining_seconds"],
                require_parent_death_containment=True).execute(publishers, request,
                    before_process_start=publisher.arm, on_process_stopped=publisher.record)

        if delivery_fault in publication_workers:
            with pytest.raises(CancellationRequested if delivery_fault == "publication_canceled" else NodeExecutionError):
                run_publication()
            mode = delivery_fault[len("publication_"):]
            with pytest.raises((ValueError, OSError)):
                settle_multi_publication_supervision(repository, request, order)
            assert "tpe_publication_settlement" not in repository.get_run("run")
            stopped_publication = inspect_multi_publication_stopped(repository, request, order)
            bill, reused = settle_multi_publication_supervision(repository, request, order, mode=mode)
            assert not reused and bill["phase"] == ("commit_uncertain" if mode == "uncommitted" else mode)
            assert bill["charged_seconds"] == stopped_publication["charged_seconds"]
            assert bill["remaining_seconds"] == stopped_publication["remaining_seconds"]
            assert bill["reserved_epochs"] == 2 and not bill["run_success_authorized"]
            assert stopped_publication["exitcode"] == {"interrupted": 90, "uncommitted": 91}.get(mode, 0)
            assert repository.get_run("run")["status"] == "running"
            assert _files(root / "tpe-delivery") == source_files
            before = _files(root)
            assert settle_multi_publication_supervision(repository, request, order, mode=mode) == (bill, True)
            with pytest.raises(OrderConflictError):
                publish_multi_tpe_delivery(repository, tmp_path, "run")
            assert _files(root) == before
            if mode in {"interrupted", "uncommitted"}:
                assert (root / "onnx/blackbox_step.onnx").is_file()
            assert (root / "tpe-publication.json").exists() is (mode == "uncommitted")
            _close_delivery_failure(repository, root, bill, canceled=mode == "canceled",
                                    recovery_fault=recovery_fault, publication_fault=recovery_publication_fault,
                                    preparation_fault=preparation_fault)
            return
        published = run_publication()
        publication_stop = inspect_multi_publication_stopped(repository, request, order)
        assert publication_stop["exitcode"] == 0 and not publication_stop["timed_out"]
        assert not publication_stop["run_success_authorized"]
        assert publication_stop["charged_seconds"] == pytest.approx(
            settled["charged_seconds"] + publication_stop["elapsed_seconds_upper_bound"])
        with pytest.raises(ValueError):
            inspect_publication_stopped(repository, request, order)
        assert published.outputs["summary"]["hpo"]["selection_values"] == selection["selection_values"]
        publication = repository.get_run("run")["tpe_publication"]
        assert publication["phase"] == "published" and not publication["run_success_authorized"]
        assert publication["charged_seconds"] == pytest.approx(
            settled["charged_seconds"] + publication["publication_elapsed_seconds"])
        assert publication_stop["elapsed_seconds_upper_bound"] >= publication["publication_elapsed_seconds"]
        assert publication["reserved_epochs"] == 2 and repository.get_run("run")["status"] == "running"
        assert _files(root / "tpe-delivery") == source_files
        before = _files(root)
        loaded = load_published_multi_tpe_delivery(repository, tmp_path, "run")
        assert loaded.metrics == published.metrics
        assert loaded.artifacts == published.artifacts
        assert loaded.outputs == published.outputs
        assert loaded.output_artifacts == published.output_artifacts
        assert _files(root) == before
        for wrong_mode in ("interrupted", "uncommitted", "failed", "canceled", "invalid"):
            with pytest.raises((ValueError, OSError)):
                settle_multi_publication_supervision(repository, request, order, mode=wrong_mode)
            assert "tpe_publication_settlement" not in repository.get_run("run")
        publication_bill, reused = settle_multi_publication_supervision(repository, request, order)
        assert not reused and publication_bill["phase"] == "published"
        assert publication_bill["charged_seconds"] == publication_stop["charged_seconds"]
        assert publication_bill["remaining_seconds"] == publication_stop["remaining_seconds"]
        assert publication_bill["reserved_epochs"] == 2 and not publication_bill["run_success_authorized"]
        assert settle_multi_publication_supervision(repository, request, order) == (publication_bill, True)
        assert repository.get_run("run")["status"] == "running"
        with pytest.raises(ValueError):
            load_published_tpe_delivery(repository, tmp_path, "run")
        with pytest.raises(OrderConflictError):
            publish_multi_tpe_delivery(repository, tmp_path, "run")
        stopped_path = root / "tpe-publication-supervised-exit.json"
        stopped_raw = stopped_path.read_bytes()
        try:
            forged_stop = json.loads(stopped_raw)
            forged_stop["binding"]["source_bill_sha256"] = "0" * 64
            stopped_path.write_bytes(_bytes(forged_stop))
            before = _files(root)
            with pytest.raises(ValueError, match="stop evidence"):
                inspect_multi_publication_stopped(repository, request, order)
            assert _files(root) == before
        finally:
            stopped_path.write_bytes(stopped_raw)
        from dsnnml.service.tpe_completion import (
            close_multi_tpe_finalization_failure,
            complete_multi_tpe_run,
            complete_tpe_run,
            inspect_multi_tpe_completion,
            load_completed_multi_tpe_run,
        )
        before = _files(root)
        proposal = inspect_multi_tpe_completion(repository, tmp_path, "run")
        assert not proposal["run_success_authorized"] and proposal["reserved_epochs"] == 2
        assert _files(root) == before and repository.get_run("run")["status"] == "running"
        with pytest.raises(ValueError):
            complete_tpe_run(repository, tmp_path, "run")
        if delivery_fault == "finalization_failed":
            class FailAfterFinalProof:
                def raise_if_requested(self, point):
                    if point == "tpe_completion_evidence_checked":
                        raise OSError("injected finalization failure after real final proof")
            with pytest.raises(OSError, match="after real final proof"):
                complete_multi_tpe_run(repository, tmp_path, "run", cancellation_token=FailAfterFinalProof())
            cost = repository.get_run("run")["tpe_finalization"]
            assert cost["phase"] == "failed" and cost["partial_files"]
            partial = _files(root / "tpe-completion")
            final, reused = close_multi_tpe_finalization_failure(repository, tmp_path, "run", error="final proof failure")
            assert not reused and final["status"] == "failed"
            assert final["tpe_finalization"] == cost
            assert _files(root / "tpe-completion") == partial
            assert close_multi_tpe_finalization_failure(
                repository, tmp_path, "run", error="final proof failure") == (final, True)
            assert _files(root / "tpe-completion") == partial
            return
        final, reused = complete_multi_tpe_run(repository, tmp_path, "run")
        assert not reused and final["status"] == "succeeded"
        assert final["tpe_completion"]["evidence"] == proposal
        assert final["tpe_finalization"]["charged_seconds"] == pytest.approx(
            publication_bill["charged_seconds"] + final["tpe_finalization"]["elapsed_seconds"])
        assert final["tpe_finalization"]["reserved_epochs"] == 2
        before = _files(root)
        assert load_completed_multi_tpe_run(repository, tmp_path, "run")["run"] == final
        assert complete_multi_tpe_run(repository, tmp_path, "run") == (final, True)
        assert _files(root) == before
        model = Path(published.artifacts["model"])
        model.write_bytes(b"tampered published model")
        before = _files(root)
        with pytest.raises(ValueError, match="artifact bytes"):
            load_published_multi_tpe_delivery(repository, tmp_path, "run")
        with pytest.raises(ValueError, match="artifact bytes"):
            load_completed_multi_tpe_run(repository, tmp_path, "run")
        assert _files(root) == before and repository.get_run("run")["tpe_publication"] == publication
