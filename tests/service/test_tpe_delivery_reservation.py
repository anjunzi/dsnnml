"""Real stopped CPU search, export and single-use local node publication."""

import json
import os
from dataclasses import replace

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_reservation import FIELD, reserve_tpe_delivery
from dsnnml.service.tpe_order_contract import CONTRACT, prepare_tpe_order
from dsnnml.service.tpe_supervision import TPEStopRecorder
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_supervision import prepared


def _completed_worker(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials

    root = context.runtime.local_workspace()
    spec = prepare_tpe_order(json.loads((root / "order.json").read_text()), root, context.runtime.run_id)
    result = execute_tpe_cnn_trials(spec["context"], spec["spec"], timeout_seconds=spec["timeout_seconds"],
                                    max_reserved_epochs=spec["max_reserved_epochs"])
    return NodeExecutionResult(outputs=result["terminal"])


def _verification_crash_worker(context):
    return _verification_fault_worker(context, crash=True)


def _verification_failed_worker(context):
    return _verification_fault_worker(context, crash=False)


def _verification_fault_worker(context, *, crash, cancel=False):
    import torch

    from dsnnml.service import cnn_execution
    from dsnnml.service.tpe_delivery_recovery import reserve_delivery_recovery

    def forbidden(*args, **kwargs):
        raise AssertionError("verification must not train or export")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    original = cnn_execution.execute_cnn_field

    def stop_after_numerical_check(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get("_inspect_progress") is not None:
            if crash:
                os._exit(94)  # Own worker, after a real numerical check and claim.
            if cancel:
                from dsnnml.domain.cancellation import CancellationRequested

                raise CancellationRequested("verification canceled after numerical check")
            raise OSError("simulated verification failure after numerical check")
        return result
    cnn_execution.execute_cnn_field = stop_after_numerical_check
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    reserve_delivery_recovery(repository, root.parent, repository.get_run(root.name)["source_job_id"], root.name,
                              cancellation_token=context.cancellation_token)
    raise AssertionError("verification crash hook was not reached")


def _preparation_crash_worker(context):
    return _preparation_fault_worker(context, crash=True)


def _preparation_failed_worker(context):
    return _preparation_fault_worker(context, crash=False)


def _preparation_fault_worker(context, *, crash, cancel=False):
    import torch

    from dsnnml.service.tpe_delivery_recovery import prepare_delivery_recovery

    def forbidden(*args, **kwargs):
        raise AssertionError("checkpoint import must not train or export")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden

    class StopAtCopy:
        def raise_if_requested(self, point):
            context.cancellation_token.raise_if_requested(point)
            if point == "hpo_checkpoint_import":
                if crash:
                    os._exit(95)  # Own worker: target file opened, first read not done.
                if cancel:
                    from dsnnml.domain.cancellation import CancellationRequested

                    raise CancellationRequested("import canceled before first read")
                raise OSError("simulated import failure before first read")
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    prepare_delivery_recovery(repository, root.parent, repository.get_run(root.name)["source_job_id"], root.name,
                              cancellation_token=StopAtCopy())
    raise AssertionError("import crash hook was not reached")


def _verification_success_worker(context):
    return _successful_preparation_worker(context, "verification")


def _preparation_success_worker(context):
    return _successful_preparation_worker(context, "preparation")


def _successful_preparation_worker(context, stage):
    import torch

    from dsnnml.service.tpe_delivery_recovery import (
        prepare_delivery_recovery,
        reserve_delivery_recovery,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("preparation worker must not train or export")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    function = reserve_delivery_recovery if stage == "verification" else prepare_delivery_recovery
    result = function(repository, root.parent, repository.get_run(root.name)["source_job_id"], root.name,
                      cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _assert_successful_preparation_worker(repository, order, jobs, child_id, stage, *, fail_import=False,
                                         export_fault=None, publication_fault=None, recover_import=False, recover_delivery=False):
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        TPEDeliveryPreparationStopRecorder,
        inspect_delivery_preparation_settlement,
        inspect_delivery_preparation_stopped,
        settle_delivery_preparation_supervision,
    )

    root = jobs / child_id
    source_id = repository.get_run(child_id)["source_job_id"]
    original_source = _files(jobs / source_id)
    context = prepare_tpe_order(order, root, child_id)["context"]
    request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder",
        _verification_success_worker if stage == "verification" else _preparation_success_worker))
    result = NodeProcessExecutor(timeout_seconds=60, require_parent_death_containment=True).execute(
        runners, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    state = repository.get_run(child_id)
    assert result.outputs == state["tpe_delivery_recovery"]
    assert result.outputs["phase"] == ("reserved" if stage == "verification" else "prepared")
    snapshot = _files(root)
    stopped = inspect_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    report = inspect_delivery_preparation_settlement(repository, request, order, owner.baseline, stage=stage, mode="complete")
    budget = (report["source_evidence"] if stage == "verification"
              else owner.baseline["authorities"][-1]["run"]["tpe_delivery_recovery"])
    if stage == "preparation" and "verification" in owner.baseline["authorities"][-1]["run"].get("tpe_preparation_success", {}):
        budget = owner.baseline["authorities"][-1]["run"]["tpe_preparation_success"]["verification"]["report"]
    assert stopped["exitcode"] == 0 and not stopped["timed_out"]
    assert report["stage_seconds_observed"] == result.outputs[stage + "_elapsed_seconds"]
    assert report["charged_seconds"] == budget["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert report["remaining_seconds"] == max(0., budget["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
    assert report["reserved_epochs"] == 2 and report["phase"] == "complete"
    assert not report["settlement_performed"] and not report["recovery_authorized"] and not report["import_authorized"]
    with pytest.raises(ValueError, match="failure ledger"):
        settle_delivery_preparation_supervision(repository, request, order, owner.baseline, stage=stage, mode="complete")
    with pytest.raises(ValueError):
        inspect_delivery_preparation_settlement(repository, request, order, owner.baseline, stage=stage, mode="failed")
    assert repository.get_run(child_id) == state and _files(root) == snapshot
    if stage == "preparation":
        pointers = list((root / result.outputs["target_trial"] / "checkpoints/in_progress").glob("*-resume.json"))
        assert len(pointers) == 1
        raw = pointers[0].read_bytes()
        try:
            pointers[0].write_text("{}")
            with pytest.raises(ValueError):
                inspect_delivery_preparation_settlement(repository, request, order, owner.baseline, stage=stage, mode="complete")
        finally:
            pointers[0].write_bytes(raw)
    assert _files(root) == snapshot and _files(jobs / source_id) == original_source
    assert repository.get_run(child_id) == state


    from dsnnml.service.tpe_delivery_preparation_supervision import (
        load_delivery_preparation_budget,
        seal_delivery_preparation_success,
    )
    from dsnnml.service.tpe_delivery_recovery import prepare_delivery_recovery
    from dsnnml.service.tpe_delivery_recovery_execution import execute_delivery_recovery

    if stage == "verification":
        with pytest.raises(ValueError, match="verification supervision.*seal"):
            prepare_delivery_recovery(repository, jobs, source_id, child_id)
        assert repository.get_run(child_id) == state and _files(root) == snapshot
    entry, reused = seal_delivery_preparation_success(repository, request, order, owner.baseline, stage=stage)
    assert not reused and entry["result"] == result.outputs
    assert entry["report"] == {**report, "settlement_performed": True}
    assert not entry["dispatch_authorized"]
    assert seal_delivery_preparation_success(repository, request, order, owner.baseline, stage=stage) == (entry, True)
    repository.upsert_run(state)  # A stale status snapshot cannot erase the success ledger.
    assert repository.get_run(child_id)["tpe_preparation_success"] == {**state.get("tpe_preparation_success", {}), stage: entry}
    with pytest.raises((ValueError, OSError)):
        execute_delivery_recovery(repository, jobs, source_id, child_id)
    if stage == "verification":
        if fail_import:
            failure_bill = _assert_stopped_preparation_worker(repository, order, jobs, child_id, "preparation",
                                                             failed=True, recover=recover_import)
            assert failure_bill["charged_seconds"] == entry["report"]["charged_seconds"] + failure_bill["stage_seconds_upper_bound"]
            assert repository.get_run(child_id)["tpe_preparation_success"]["verification"] == entry
            assert failure_bill["reserved_epochs"] == 2 and not failure_bill["recovery_authorized"]
            return failure_bill
        imported_entry = _assert_successful_preparation_worker(repository, order, jobs, child_id, "preparation",
                                                               export_fault=export_fault, publication_fault=publication_fault,
                                                               recover_delivery=recover_delivery)
        imported = imported_entry["result"]
        assert imported["charged_seconds"] == entry["report"]["charged_seconds"] + imported["preparation_elapsed_seconds"]
        assert imported_entry["report"]["charged_seconds"] == entry["report"]["charged_seconds"] + imported_entry["report"]["stage_seconds_upper_bound"]
        assert repository.get_run(child_id)["tpe_preparation_success"]["verification"] == entry
        assert imported["reserved_epochs"] == 2
        return imported_entry
    with pytest.raises(ValueError):
        prepare_delivery_recovery(repository, jobs, source_id, child_id)
    if stage == "preparation":
        from dsnnml.service.order_repository import ReadOnlyRunRepository
        from dsnnml.service.tpe_delivery_recovery_supervision import (
            TPERecoveryExportStopRecorder,
            inspect_recovery_export_settlement,
            inspect_recovery_export_stopped,
            settle_recovery_export_supervision,
        )

        assert load_delivery_preparation_budget(repository, request, order, result.outputs) == entry["report"]
    assert repository.get_run(child_id)["tpe_delivery_recovery"] == result.outputs
    assert _files(root) == snapshot and _files(jobs / source_id) == original_source
    export_owner = TPERecoveryExportStopRecorder(repository, request, order, result.outputs)
    export_runners = NodeRunnerRegistry()
    workers = {None: _recovery_export_worker, "failed": _recovery_export_worker_failed,
               "canceled": _recovery_export_worker_canceled, "interrupted": _recovery_export_worker_crashed,
               "uncommitted": _recovery_export_worker_commit_crashed}
    export_runners.register(FunctionNodeRunner("CNNFieldEncoder", workers[export_fault]))
    executor = NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True)
    if export_fault is None:
        executor.execute(export_runners, request, before_process_start=export_owner.arm, on_process_stopped=export_owner.record)
    else:
        from dsnnml.domain.cancellation import CancellationRequested
        from dsnnml.service.node_runner import NodeExecutionError

        with pytest.raises(CancellationRequested if export_fault == "canceled" else NodeExecutionError):
            executor.execute(export_runners, request, before_process_start=export_owner.arm, on_process_stopped=export_owner.record)
    stopped = inspect_recovery_export_stopped(request, order, result.outputs)
    assert not stopped["timed_out"] and stopped["tree_exit_status"] == "observed_empty_owned_job"
    assert stopped["exitcode"] == {"interrupted": 92, "uncommitted": 93}.get(export_fault, 0)
    terminal = repository.get_run(child_id)["tpe_delivery_recovery"]
    expected_phase = "executing" if export_fault in {"interrupted", "uncommitted"} else export_fault or "exported"
    assert terminal["phase"] == expected_phase
    if expected_phase != "executing":
        assert terminal["charged_seconds"] == entry["report"]["charged_seconds"] + terminal["execution_elapsed_seconds"]
        assert terminal["remaining_seconds"] == max(0., entry["report"]["remaining_seconds"] - terminal["execution_elapsed_seconds"])
    mode = export_fault if export_fault in {"interrupted", "uncommitted"} else "complete"
    files_after_stop = _files(root)
    if mode != "complete":
        with pytest.raises((ValueError, OSError)):
            settle_recovery_export_supervision(repository, request, order)
        assert "tpe_recovery_export_settlement" not in repository.get_run(child_id)
    bill, reused = settle_recovery_export_supervision(repository, request, order, mode=mode)
    assert not reused and bill["phase"] == ("commit_uncertain" if mode == "uncommitted" else
                                          "interrupted" if mode == "interrupted" else expected_phase)
    assert bill["charged_seconds"] == entry["report"]["charged_seconds"] + bill["execution_seconds_upper_bound"]
    assert bill["remaining_seconds"] == max(0., entry["report"]["remaining_seconds"] - bill["execution_seconds_upper_bound"])
    assert bill["execution_seconds_upper_bound"] == stopped["elapsed_seconds_upper_bound"]
    assert settle_recovery_export_supervision(repository, request, order, mode=mode) == (bill, True)
    assert inspect_recovery_export_settlement(ReadOnlyRunRepository(repository.db_path), request, order,
                                             mode=mode) == {**bill, "settlement_performed": False}
    assert load_delivery_preparation_budget(repository, request, order, result.outputs) == entry["report"]
    assert repository.get_run(child_id)["tpe_preparation_success"]["preparation"] == entry
    assert _files(jobs / source_id) == original_source
    assert repository.get_run(child_id)["status"] == "running" and bill["reserved_epochs"] == 2
    assert not bill["publication_authorized"]
    with pytest.raises(ValueError, match="unused prepared"):
        execute_delivery_recovery(repository, jobs, source_id, child_id)
    with pytest.raises(ValueError):
        export_owner.arm()
    assert repository.get_run(child_id)["tpe_delivery_recovery"] == terminal
    assert _files(root) == files_after_stop
    if export_fault is None:
        from dsnnml.service.tpe_publication import (
            TPEPublicationStopRecorder,
            inspect_publication_settlement,
            inspect_publication_stopped,
            load_published_tpe_delivery,
            publish_tpe_delivery,
            settle_publication_supervision,
        )

        recovery_files = _files(root / "tpe-delivery-recovery")
        publication_owner = TPEPublicationStopRecorder(repository, request, order, bill)
        publication_runners = NodeRunnerRegistry()
        if publication_fault is not None:
            from dsnnml.domain.cancellation import CancellationRequested
            from dsnnml.service.node_runner import NodeExecutionError

            workers = {"failed": _publication_worker_failed, "canceled": _publication_worker_canceled,
                       "interrupted": _publication_worker_crashed, "uncommitted": _publication_worker_commit_crashed}
            publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", workers[publication_fault]))
            with pytest.raises(CancellationRequested if publication_fault == "canceled" else NodeExecutionError):
                NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
                    publication_runners, request, before_process_start=publication_owner.arm,
                    on_process_stopped=publication_owner.record)
            mode = publication_fault
            current = repository.get_run(child_id)
            assert current["tpe_publication"]["phase"] == (mode if mode in {"failed", "canceled"} else "publishing")
            assert (root / "tpe-publication.json").exists() == (mode == "uncommitted")
            assert (root / "onnx/blackbox_step.onnx").is_file() == (mode in {"interrupted", "uncommitted"})
            frozen_files = _files(root)
            readonly = ReadOnlyRunRepository(repository.db_path)
            with pytest.raises(ValueError):
                load_published_tpe_delivery(readonly, jobs, child_id)
            with pytest.raises((ValueError, OSError)):
                settle_publication_supervision(repository, request, order)
            assert "tpe_publication_settlement" not in repository.get_run(child_id)
            stopped = inspect_publication_stopped(readonly, request, order)
            assert stopped["exitcode"] == {"interrupted": 90, "uncommitted": 91}.get(mode, 0)
            assert not stopped["timed_out"] and stopped["tree_exit_status"] == "observed_empty_owned_job"
            audited = inspect_publication_settlement(readonly, request, order, mode=mode)
            assert audited["phase"] == ("commit_uncertain" if mode == "uncommitted" else mode)
            if mode in {"failed", "canceled"}:
                assert audited["error_type"] == ("CancellationRequested" if publication_fault == "canceled" else "OSError")
            final_bill, reused = settle_publication_supervision(repository, request, order, mode=mode)
            assert not reused and final_bill == {**audited, "settlement_performed": True}
            assert final_bill["charged_seconds"] == bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
            assert final_bill["remaining_seconds"] == max(0., bill["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
            assert final_bill["reserved_epochs"] == 2 and not final_bill["run_success_authorized"]
            assert settle_publication_supervision(repository, request, order, mode=mode) == (final_bill, True)
            assert inspect_publication_settlement(readonly, request, order, mode=mode) == audited
            assert load_delivery_preparation_budget(repository, request, order, result.outputs) == entry["report"]
            with pytest.raises(ValueError, match="already consumed"):
                publish_tpe_delivery(repository, jobs, child_id)
            with pytest.raises(ValueError):
                publication_owner.arm()
            assert repository.get_run(child_id)["tpe_publication"] == current["tpe_publication"]
            assert repository.get_run(child_id)["status"] == "running"
            assert _files(root) == frozen_files
            assert _files(root / "tpe-delivery-recovery") == recovery_files
            assert _files(jobs / source_id) == original_source
            if publication_fault == "failed":
                # Closing the outer Run is a test-owner action, never a side
                # effect of inspecting or settling a node's publication bill.
                closed = {**repository.get_run(child_id), "status": "failed",
                          "finished_at": "2026-10-12T12:00:00+08:00", "error": "outer publication failure"}
                repository.upsert_run(closed)
                status = root / "status.json"
                status.write_text(json.dumps(closed))
                closed_files = _files(root)
                assert inspect_publication_settlement(readonly, request, order, mode=mode) == audited
                assert load_delivery_preparation_budget(readonly, request, order, result.outputs) == entry["report"]
                assert repository.get_run(child_id) == closed and _files(root) == closed_files
                status.write_text(json.dumps({**closed, "error": "incorrect replica"}))
                try:
                    with pytest.raises(ValueError, match="disk lifecycle"):
                        inspect_publication_settlement(readonly, request, order, mode=mode)
                finally:
                    status.write_bytes(closed_files["status.json"])
                assert _files(root) == closed_files and _files(jobs / source_id) == original_source
            if recover_delivery:
                _assert_third_delivery(repository, order, jobs, child_id, final_bill, "publication", source_id)
            return entry
        publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", _publication_worker))
        delivered = NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
            publication_runners, request, before_process_start=publication_owner.arm,
            on_process_stopped=publication_owner.record)
        delivered.output_artifacts["predictions"].validate()
        assert delivered.outputs["summary"]["hpo"]["selected_trial"] == result.outputs["evidence"]["selection"]["selected_trial"]
        published = repository.get_run(child_id)["tpe_publication"]
        assert published["phase"] == "published"
        assert published["artifacts"]["model"]["path"] == "onnx/blackbox_step.onnx"
        assert published["artifacts"]["checkpoint"]["path"] == "cnn/cnn_field.pt"
        final_bill, reused = settle_publication_supervision(repository, request, order)
        assert not reused and final_bill["phase"] == "published" and final_bill["reserved_epochs"] == 2
        assert final_bill["charged_seconds"] == bill["charged_seconds"] + final_bill["elapsed_seconds_upper_bound"]
        assert final_bill["remaining_seconds"] == max(0., bill["remaining_seconds"] - final_bill["elapsed_seconds_upper_bound"])
        assert not final_bill["run_success_authorized"]
        assert settle_publication_supervision(repository, request, order) == (final_bill, True)
        published_files = _files(root)
        loaded = load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), jobs, child_id)
        # Worker envelope binding is transient (init=False), not part of the
        # persisted node artifact result. Check it separately, then compare all
        # persistent outputs/artifacts exactly, as the existing reload tests do.
        assert (delivered.component, delivered.node_id, delivered.stage_id) == (
            context.component, context.node_id, context.stage_id)
        assert loaded.to_transport_dict() == replace(delivered).to_transport_dict()
        assert load_delivery_preparation_budget(repository, request, order, result.outputs) == entry["report"]
        # Earlier valid preparation must not certify a corrupted publication.
        current = repository.get_run(child_id)
        corrupt = json.loads(json.dumps(current))
        corrupt["tpe_publication"]["charged_seconds"] = 0.
        with repository._connect() as connection:
            repository._upsert_run(connection, corrupt)
        try:
            with pytest.raises(ValueError):
                load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), jobs, child_id)
        finally:
            with repository._connect() as connection:
                repository._upsert_run(connection, current)
        model = root / published["artifacts"]["model"]["path"]
        raw_model = model.read_bytes()
        try:
            model.write_bytes(b"corrupted published model")
            with pytest.raises(ValueError):
                load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), jobs, child_id)
        finally:
            model.write_bytes(raw_model)
        assert _files(root) == published_files
        assert _files(root / "tpe-delivery-recovery") == recovery_files
        assert _files(jobs / source_id) == original_source
        assert repository.get_run(child_id)["status"] == "running"
        from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run

        final, reused = complete_tpe_run(repository, jobs, child_id)
        assert not reused and final["status"] == "succeeded"
        reloaded = load_completed_tpe_run(ReadOnlyRunRepository(repository.db_path), jobs, child_id)
        assert reloaded["run"] == final
        assert load_delivery_preparation_budget(repository, request, order, result.outputs) == entry["report"]
        assert {name: data for name, data in _files(root).items()
                if not name.replace("\\", "/").startswith("tpe-completion/")} == published_files
        assert _files(jobs / source_id) == original_source
    elif recover_delivery:
        _assert_third_delivery(repository, order, jobs, child_id, bill, "recovery_export", source_id)
    return entry


def _assert_stopped_preparation_worker(repository, order, jobs, child_id, stage, *, failed=False, recover=False, success=False,
                                     fail_import=False, export_fault=None, publication_fault=None, recover_delivery=False):
    if success:
        return _assert_successful_preparation_worker(repository, order, jobs, child_id, stage,
                                                     fail_import=fail_import, export_fault=export_fault,
                                                     publication_fault=publication_fault, recover_import=recover,
                                                     recover_delivery=recover_delivery)
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        TPEDeliveryPreparationStopRecorder,
        inspect_closed_delivery_preparation,
        inspect_delivery_preparation_settlement,
        inspect_delivery_preparation_stopped,
        settle_delivery_preparation_supervision,
    )
    from dsnnml.service.tpe_delivery_recovery import (
        load_prepared_delivery_recovery,
        prepare_delivery_recovery,
        reserve_delivery_recovery,
    )
    from dsnnml.service.tpe_delivery_recovery_execution import execute_delivery_recovery

    root = jobs / child_id
    source_id = repository.get_run(child_id)["source_job_id"]
    source_files = _files(jobs / source_id)
    context = prepare_tpe_order(order, root, child_id)["context"]
    request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    runners = NodeRunnerRegistry()
    worker = {("verification", False): _verification_crash_worker,
              ("verification", True): _verification_failed_worker,
              ("preparation", False): _preparation_crash_worker,
              ("preparation", True): _preparation_failed_worker}[(stage, failed)]
    runners.register(FunctionNodeRunner("CNNFieldEncoder", worker))
    with pytest.raises(NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=60, require_parent_death_containment=True).execute(
            runners, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    report = inspect_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert report["exitcode"] == (0 if failed else (94 if stage == "verification" else 95))
    assert not report["timed_out"] and report["elapsed_seconds_upper_bound"] > 0
    assert not report["settlement_performed"] and not report["recovery_authorized"]
    state = repository.get_run(child_id)["tpe_delivery_recovery"]
    assert state["phase"] == (stage + "_failed" if failed else (
        "verifying" if stage == "verification" else "preparing"))
    if failed:
        assert state["error_type"] == "OSError"
        assert 0 < state[stage + "_elapsed_seconds"] <= report["elapsed_seconds_upper_bound"]
    if stage == "verification":
        assert not (root / "tpe-delivery-recovery").exists()
    else:
        partial = _files(root / "tpe-delivery-recovery")
        assert "reservation.json" in partial
        assert any("checkpoints/in_progress/" in name.replace("\\", "/") and value == b""
                   for name, value in partial.items())
    before = _files(root)
    for function in (reserve_delivery_recovery, prepare_delivery_recovery,
                     load_prepared_delivery_recovery, execute_delivery_recovery):
        with pytest.raises(ValueError):
            function(repository, jobs, source_id, child_id)
    assert _files(root) == before and _files(jobs / source_id) == source_files
    assert repository.get_run(child_id)["status"] == "running"
    mode = "failed" if failed else "interrupted"
    with pytest.raises(ValueError):
        settle_delivery_preparation_supervision(repository, request, order, owner.baseline,
            stage=stage, mode="interrupted" if failed else "failed")
    bill, reused = settle_delivery_preparation_supervision(repository, request, order, owner.baseline,
                                                          stage=stage, mode=mode)
    assert not reused and bill["settlement_performed"]
    starting = (owner.baseline["authorities"][-1]["run"]["tpe_delivery_recovery"] if stage == "preparation"
                else bill["source_evidence"])
    verification_ledger = owner.baseline["authorities"][-1]["run"].get("tpe_preparation_success", {}).get("verification")
    if stage == "preparation" and verification_ledger:
        starting = verification_ledger["report"]
    assert bill["charged_seconds"] == starting["charged_seconds"] + report["elapsed_seconds_upper_bound"]
    assert bill["remaining_seconds"] == max(0., starting["remaining_seconds"] - report["elapsed_seconds_upper_bound"])
    assert bill["reserved_epochs"] == starting["reserved_epochs"] == 2
    assert bill["stage_seconds_observed"] == (state[stage + "_elapsed_seconds"] if failed else None)
    assert not bill["recovery_authorized"] and not bill["import_authorized"] and not bill["run_success_authorized"]
    assert settle_delivery_preparation_supervision(repository, request, order, owner.baseline,
        stage=stage, mode=mode) == (bill, True)
    assert inspect_delivery_preparation_settlement(repository, request, order, owner.baseline,
        stage=stage, mode=mode) == {**bill, "settlement_performed": False}
    for function in (reserve_delivery_recovery, prepare_delivery_recovery,
                     load_prepared_delivery_recovery, execute_delivery_recovery):
        with pytest.raises(ValueError):
            function(repository, jobs, source_id, child_id)
    assert _files(root) == before and _files(jobs / source_id) == source_files
    assert repository.get_run(child_id)["status"] == "running"

    # Test owner closes the outer Run; the settlement itself never does so.
    closed = {**repository.get_run(child_id), "status": "failed",
              "finished_at": "2026-10-12T10:00:00+08:00", "error": "supervised preparation failure"}
    repository.upsert_run(closed)
    status_path = root / "status.json"
    status_path.write_text(json.dumps(closed), encoding="utf-8")
    closed_files = _files(root)
    assert inspect_closed_delivery_preparation(repository, request, order) == bill
    assert _files(root) == closed_files and _files(jobs / source_id) == source_files
    assert repository.get_run(child_id) == closed
    with pytest.raises(ValueError):
        settle_delivery_preparation_supervision(repository, request, order, owner.baseline, stage=stage, mode=mode)
    status_path.write_text(json.dumps({**closed, "error": "mismatched closure"}), encoding="utf-8")
    with pytest.raises(ValueError, match="disk lifecycle"):
        inspect_closed_delivery_preparation(repository, request, order)
    status_path.write_bytes(closed_files["status.json"])
    if verification_ledger and not recover:
        return bill
    if not recover:
        return
    return _assert_third_delivery(repository, order, jobs, child_id, bill, "preparation", source_id)


def _assert_third_delivery(repository, order, jobs, child_id, bill, kind, source_id):
    from dsnnml.service.tpe_delivery_recovery import (
        load_prepared_delivery_recovery,
        prepare_delivery_recovery,
        reserve_delivery_recovery,
    )

    root = jobs / child_id
    if repository.get_run(child_id)["status"] == "running":
        closed = {**repository.get_run(child_id), "status": "failed",
                  "finished_at": "2026-10-12T12:00:00+08:00", "error": "outer delivery failure"}
        repository.upsert_run(closed)
        (root / "status.json").write_text(json.dumps(closed))
    closed_files, source_files = _files(root), _files(jobs / source_id)

    from dsnnml.service.tpe_delivery_recovery import inspect_delivery_recovery
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        TPERecoveryExportStopRecorder,
        settle_recovery_export_supervision,
    )
    from tests.service.test_tpe_retry_registration import child

    parent = repository.get_run_with_order(child_id)
    proposal = {key: value for key, value in child(parent, "after-delivery-failure").items()
                if not key.startswith("tpe_")}
    registered, existed = repository.reserve_retry(source=parent, initial_run=proposal)
    assert not existed and registered["attempt"] == 3
    next_id = registered["job_id"]
    next_run = {**registered, "status": "running", "finished_at": None, "error": None}
    repository.upsert_run(next_run)
    next_root = jobs / next_id
    next_root.mkdir()
    (next_root / "order.json").write_text(json.dumps(order))
    (next_root / "status.json").write_text(json.dumps(next_run))
    evidence = inspect_delivery_recovery(repository, jobs, child_id, next_id)
    assert evidence["bill_kind"] == kind and evidence["source_run_id"] == child_id
    assert evidence["checkpoint_run_id"] == (source_id if kind == "preparation" else child_id)
    assert evidence["search_run_id"] == source_id
    assert evidence["source_checkpoint_path"] == ("tpe/trial-001" if kind == "preparation" else "tpe-delivery-recovery/trial-001")
    assert evidence["charged_seconds"] == bill["charged_seconds"]
    assert evidence["remaining_seconds"] == bill["remaining_seconds"]
    expected_selection = (bill["source_evidence"]["selection"] if kind == "preparation" else
                          parent["run"]["tpe_delivery_recovery"]["evidence"]["selection"])
    assert evidence["selection"] == expected_selection
    # Private SQL mutation models corrupted protected evidence, not a supported API.
    # Even internally stored claims cannot replace their actual source proof.
    corruptions = [("charged_seconds", 0.)]
    if kind == "preparation":
        corruptions += [("checkpoint_run_id", child_id), ("source_checkpoint_path", "tpe-delivery-recovery/trial-001")]
    bill_field = {"preparation": "tpe_preparation_settlement", "recovery_export": "tpe_recovery_export_settlement",
                  "publication": "tpe_publication_settlement"}[kind]
    for field, value in corruptions:
        corrupted = json.loads(json.dumps(parent["run"]))
        if field == "charged_seconds":
            corrupted[bill_field][field] = value
        else:
            corrupted["tpe_preparation_settlement"]["source_evidence"][field] = value
        with repository._connect() as connection:
            repository._upsert_run(connection, corrupted)
        try:
            with pytest.raises(ValueError):
                inspect_delivery_recovery(repository, jobs, child_id, next_id)
            assert "tpe_delivery_recovery" not in repository.get_run(next_id)
            assert not (next_root / "tpe-delivery-recovery").exists()
        finally:
            with repository._connect() as connection:
                repository._upsert_run(connection, parent["run"])
    assert _files(root) == closed_files and _files(jobs / source_id) == source_files
    reserved = reserve_delivery_recovery(repository, jobs, child_id, next_id)
    assert reserved["charged_seconds"] == bill["charged_seconds"] + reserved["verification_elapsed_seconds"]
    imported = prepare_delivery_recovery(repository, jobs, child_id, next_id)
    assert imported["reserved_epochs"] == 2
    assert imported["charged_seconds"] == reserved["charged_seconds"] + imported["preparation_elapsed_seconds"]
    assert load_prepared_delivery_recovery(repository, jobs, child_id, next_id) == imported
    next_context = prepare_tpe_order(order, next_root, next_id)["context"]
    next_request = NodeExecutionRequest(f"{next_id}:{next_context.stage_id}:{next_context.node_id}",
                                       next_context.envelope, next_context.runtime)
    next_owner = TPERecoveryExportStopRecorder(repository, next_request, order, imported)
    next_runners = NodeRunnerRegistry()
    next_runners.register(FunctionNodeRunner("CNNFieldEncoder", _recovery_export_worker))
    NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
        next_runners, next_request, before_process_start=next_owner.arm, on_process_stopped=next_owner.record)
    next_bill, existed = settle_recovery_export_supervision(repository, next_request, order)
    assert not existed and next_bill["phase"] == "exported"
    assert next_bill["charged_seconds"] > imported["charged_seconds"] > bill["charged_seconds"]
    assert next_bill["reserved_epochs"] == 2 and not next_bill["publication_authorized"]
    assert _files(root) == closed_files and _files(jobs / source_id) == source_files
    assert repository.get_run(next_id)["status"] == "running"

    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_publication import (
        TPEPublicationStopRecorder,
        load_published_tpe_delivery,
        settle_publication_supervision,
    )

    recovery_files = _files(next_root / "tpe-delivery-recovery")
    publication_owner = TPEPublicationStopRecorder(repository, next_request, order, next_bill)
    publication_runners = NodeRunnerRegistry()
    publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", _publication_worker))
    delivered = NodeProcessExecutor(timeout_seconds=300, require_parent_death_containment=True).execute(
        publication_runners, next_request, before_process_start=publication_owner.arm,
        on_process_stopped=publication_owner.record)
    delivered.output_artifacts["predictions"].validate()
    assert delivered.outputs["summary"]["hpo"]["selected_trial"] == evidence["selection"]["selected_trial"]
    published = repository.get_run(next_id)["tpe_publication"]
    assert published["phase"] == "published"
    assert published["artifacts"]["model"]["path"] == "onnx/blackbox_step.onnx"
    assert published["artifacts"]["checkpoint"]["path"] == "cnn/cnn_field.pt"
    final_bill, reused = settle_publication_supervision(repository, next_request, order)
    assert not reused and final_bill["phase"] == "published" and final_bill["reserved_epochs"] == 2
    assert final_bill["charged_seconds"] == next_bill["charged_seconds"] + final_bill["elapsed_seconds_upper_bound"]
    assert final_bill["remaining_seconds"] == pytest.approx(max(0., 300. - final_bill["charged_seconds"]))
    assert not final_bill["run_success_authorized"]
    snapshot = _files(next_root)
    loaded = load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), jobs, next_id)
    assert loaded.to_transport_dict() == replace(delivered).to_transport_dict()
    from dsnnml.service.tpe_completion import inspect_tpe_completion

    completion = inspect_tpe_completion(ReadOnlyRunRepository(repository.db_path), jobs, next_id)
    assert not completion["run_success_authorized"]
    assert completion["charged_seconds"] == final_bill["charged_seconds"]
    assert completion["remaining_seconds"] == final_bill["remaining_seconds"]
    assert completion["reserved_epochs"] == 2
    assert completion["acceptance"]["status"] == "not_requested"
    assert completion["summary"]["hpo"] == loaded.outputs["summary"]["hpo"]
    original_card = json.loads((next_root / "card.json").read_text())
    assert completion["final_card"] == {**original_card, "acceptance": completion["acceptance"]}
    assert _files(next_root) == snapshot
    assert _files(next_root / "tpe-delivery-recovery") == recovery_files
    assert _files(root) == closed_files and _files(jobs / source_id) == source_files
    assert repository.get_run(next_id)["status"] == "running"
    from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run

    final, reused = complete_tpe_run(repository, jobs, next_id)
    assert not reused and final["status"] == "succeeded"
    assert final["tpe_completion"]["evidence"] == completion
    closed = load_completed_tpe_run(ReadOnlyRunRepository(repository.db_path), jobs, next_id)
    assert closed["run"] == final and closed["evidence"] == completion
    assert {name: data for name, data in _files(next_root).items()
            if not name.replace("\\", "/").startswith("tpe-completion/")} == snapshot
    assert _files(root) == closed_files and _files(jobs / source_id) == source_files
    return bill


def _export_worker(context):
    import torch

    from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery

    def forbid_training(*args, **kwargs):
        raise AssertionError("export worker updated model weights")
    torch.optim.Adam.step = forbid_training
    root = context.runtime.local_workspace()
    result = execute_reserved_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                          cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _export_worker_crashed(context):
    import torch

    def stop_during_export(*args, **kwargs):
        os._exit(88)  # Only this owned test child process.
    torch.onnx.export = stop_during_export
    return _export_worker(context)


def _export_worker_commit_crashed(context):
    original = ProductionOrderRepository._upsert_run
    def crash(self, connection, info):
        original(self, connection, info)
        if info.get(FIELD, {}).get("phase") == "exported":
            os._exit(89)  # Own test worker: the SQLite write must roll back.
    ProductionOrderRepository._upsert_run = crash
    return _export_worker(context)


def _export_worker_failed(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("owned export failure")
    torch.onnx.export = fail
    return _export_worker(context)


def _export_worker_canceled(context):
    import torch

    from dsnnml.domain.cancellation import CancellationRequested

    def cancel(*args, **kwargs):
        raise CancellationRequested("owned export cancellation", "onnx_export")
    torch.onnx.export = cancel
    return _export_worker(context)


def _publication_worker_crashed(context):
    from dsnnml.service import tpe_publication

    original = tpe_publication._publish

    def crash(pairs, publication_context):
        original(pairs[:1], publication_context)
        os._exit(90)  # Only this owned child; leave the first published file.

    tpe_publication._publish = crash
    return _publication_worker(context)


def _publication_worker(context):
    import torch

    from dsnnml.service.tpe_publication import publish_tpe_delivery

    def forbidden(*args, **kwargs):
        raise AssertionError("publication must not train or export")
    torch.optim.Adam.step = forbidden
    torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    return publish_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                cancellation_token=context.cancellation_token)


def _publication_worker_failed(context):
    from dsnnml.service import tpe_publication

    def fail(*args, **kwargs):
        raise OSError("owned publication copy failure")

    tpe_publication.shutil.copyfile = fail
    return _publication_worker(context)


def _publication_worker_canceled(context):
    from dsnnml.domain.cancellation import CancellationRequested

    class CancelSecondFile:
        count = 0

        def raise_if_requested(self, point):
            context.cancellation_token.raise_if_requested(point)
            if point == "cnn_publish":
                self.count += 1
                if self.count == 2:
                    raise CancellationRequested("owned publication cancellation", point)

    return _publication_worker(replace(context, cancellation_token=CancelSecondFile()))


def _publication_worker_commit_crashed(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, info):
        original(self, connection, info)
        if info.get("tpe_publication", {}).get("phase") == "published":
            os._exit(91)  # Own child only: receipt exists, uncommitted SQLite rolls back.

    ProductionOrderRepository._upsert_run = crash
    return _publication_worker(context)


def _recovery_export_worker(context):
    import torch

    from dsnnml.service.tpe_delivery_recovery_execution import execute_delivery_recovery

    def forbid_training(*args, **kwargs):
        raise AssertionError("recovery worker updated model weights")
    torch.optim.Adam.step = forbid_training
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    source_id = repository.get_run(root.name)["source_job_id"]
    result = execute_delivery_recovery(repository, root.parent, source_id, root.name,
                                       cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _recovery_export_worker_crashed(context):
    import torch

    def crash(*args, **kwargs):
        os._exit(92)  # Own test worker only, during recovery ONNX export.
    torch.onnx.export = crash
    return _recovery_export_worker(context)


def _recovery_export_worker_commit_crashed(context):
    original = ProductionOrderRepository._upsert_run

    def crash(self, connection, info):
        original(self, connection, info)
        if info.get("tpe_delivery_recovery", {}).get("phase") == "exported":
            os._exit(93)  # Own child only; leave receipt but roll back SQLite.
    ProductionOrderRepository._upsert_run = crash
    return _recovery_export_worker(context)


def _recovery_export_worker_failed(context):
    import torch

    def fail(*args, **kwargs):
        raise OSError("owned recovery worker export failure")
    torch.onnx.export = fail
    return _recovery_export_worker(context)


def _recovery_export_worker_canceled(context):
    import torch

    from dsnnml.domain.cancellation import CancellationRequested

    def cancel(*args, **kwargs):
        raise CancellationRequested("owned recovery worker export cancellation", "test_export")
    torch.onnx.export = cancel
    return _recovery_export_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job supervision")
@pytest.mark.parametrize("fault", [None, "missing_stop", "export", "commit", "existing_directory",
                                  "supervised", "supervised_crash", "supervised_commit",
                                  "supervised_failed", "supervised_canceled",
                                  "publish_existing", "publish_commit", "publish_cancel", "publish_concurrent",
                                  "publish_hard_exit", "publish_commit_exit", "publish_worker",
                                  "publish_worker_failed", "publish_worker_canceled",
                                  "import_existing", "import_cancel", "import_commit",
                                  "recovery_export_fail", "recovery_export_cancel", "recovery_export_commit", "recovery_export_existing",
                                  "recovery_worker", "recovery_worker_crash", "recovery_worker_commit",
                                  "recovery_worker_failed", "recovery_worker_canceled",
                                  "recovery_source_claim", "recovery_source_commit",
                                  "recovered_publish_failed", "recovered_publish_canceled",
                                  "recovered_publish_crashed", "recovered_publish_commit", "multi_export_source",
                                  "multi_publication_source", "multi_publication_interrupted_source",
                                  "multi_publication_uncommitted_source", "verification_worker_crash", "preparation_worker_crash",
                                  "verification_worker_failed", "preparation_worker_failed",
                                  "verification_failed_source", "preparation_interrupted_source",
                                  "verification_interrupted_source", "preparation_failed_source",
                                  "verification_worker_success", "preparation_worker_success", "supervised_import_failed",
                                  "sealed_export_failed", "sealed_export_canceled", "sealed_export_interrupted", "sealed_export_uncommitted",
                                  "sealed_publish_failed", "sealed_publish_canceled", "sealed_publish_interrupted", "sealed_publish_uncommitted",
                                  "sealed_import_failed_source", "sealed_export_failed_source", "sealed_publish_failed_source",
                                  "root_completion"])
def test_root_delivery_reservation_uses_stopped_budget_once(tmp_path, monkeypatch, fault):
    root_completion = fault == "root_completion"
    if root_completion:
        fault = "publish_worker"
    recover_sealed_delivery = fault in {"sealed_export_failed_source", "sealed_publish_failed_source"}
    fault = {"sealed_export_failed_source": "sealed_export_failed",
             "sealed_publish_failed_source": "sealed_publish_failed"}.get(fault, fault)
    sealed_publication_fault = {"sealed_publish_failed": "failed", "sealed_publish_canceled": "canceled",
                               "sealed_publish_interrupted": "interrupted", "sealed_publish_uncommitted": "uncommitted"}.get(fault)
    if sealed_publication_fault:
        fault = "verification_worker_success"
    sealed_export_fault = {"sealed_export_failed": "failed", "sealed_export_canceled": "canceled",
                          "sealed_export_interrupted": "interrupted", "sealed_export_uncommitted": "uncommitted"}.get(fault)
    if sealed_export_fault:
        fault = "verification_worker_success"
    recover_sealed_import = fault == "sealed_import_failed_source"
    fail_supervised_import = fault in {"supervised_import_failed", "sealed_import_failed_source"}
    if fail_supervised_import:
        fault = "verification_worker_success"
    preparation_recover = recover_sealed_import or fault in {"verification_failed_source", "preparation_interrupted_source",
                                   "verification_interrupted_source", "preparation_failed_source"}
    fault = {"verification_failed_source": "verification_worker_failed",
             "preparation_interrupted_source": "preparation_worker_crash",
             "verification_interrupted_source": "verification_worker_crash",
             "preparation_failed_source": "preparation_worker_failed"}.get(fault, fault)
    preparation_failed = fault in ("verification_worker_failed", "preparation_worker_failed")
    preparation_success = fault in ("verification_worker_success", "preparation_worker_success")
    preparation_stage = {"verification_worker_crash": "verification", "preparation_worker_crash": "preparation",
                         "verification_worker_failed": "verification", "preparation_worker_failed": "preparation",
                         "verification_worker_success": "verification", "preparation_worker_success": "preparation"}.get(fault)
    if preparation_stage:
        fault = "publish_worker_failed"
    publication_source_mode = {"multi_publication_source": "failed",
                               "multi_publication_interrupted_source": "interrupted",
                               "multi_publication_uncommitted_source": "uncommitted"}.get(fault)
    multi_publication = publication_source_mode is not None
    multi_source = fault == "multi_export_source" or multi_publication
    if multi_source:
        fault = "recovery_worker" if multi_publication else "recovery_worker_failed"
    recovered_publication = fault if isinstance(fault, str) and fault.startswith("recovered_publish_") else None
    if recovered_publication:
        fault = "recovery_worker"
    recovery_source_fault = fault if fault in {"recovery_source_claim", "recovery_source_commit"} else None
    if recovery_source_fault:
        fault = "recovery_worker"
    recovery_worker = fault if fault in {"recovery_worker", "recovery_worker_crash", "recovery_worker_commit",
                                        "recovery_worker_failed", "recovery_worker_canceled"} else None
    if recovery_worker:
        fault = "publish_worker_failed"
    recovery_export_fault = fault if fault in {
        "recovery_export_fail", "recovery_export_cancel", "recovery_export_commit", "recovery_export_existing"} else None
    if recovery_export_fault:
        fault = "publish_worker_failed"
    import_fault = fault if fault in {"import_existing", "import_cancel", "import_commit"} else None
    if import_fault:
        fault = "publish_worker_failed"
    concurrent_publication = fault == "publish_concurrent"
    worker_publication = fault == "publish_worker"
    publication_fault = fault if fault in {"publish_existing", "publish_commit", "publish_cancel",
                                          "publish_hard_exit", "publish_commit_exit",
                                          "publish_worker_failed", "publish_worker_canceled"} else None
    if publication_fault or concurrent_publication or worker_publication:
        fault = "supervised"
    missing_stop = fault == "missing_stop"
    # Same one candidate/two epochs. Fix the larger full-chain budget before any
    # work, including success supervision, export and publication revalidation.
    full_supervised_publication = preparation_success and not fail_supervised_import and not sealed_export_fault
    order, request, root = prepared(tmp_path, timeout_seconds=300 if multi_source or preparation_recover or full_supervised_publication or recover_sealed_delivery else 120)
    repository = ProductionOrderRepository(tmp_path)
    run = {"job_id": "run", "order_id": order["order_id"], "status": "pending", "device": "cpu",
           "root_job_id": "run", "source_job_id": "", "attempt": 1,
           "delivery_options": {}, "internal_execution_contract": CONTRACT}
    repository.reserve(order=order, job_id="run", request_fingerprint="delivery-reservation-test",
                       idempotency_key=None, initial_run=run)
    run["status"] = "running"
    repository.upsert_run(run)
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(run))
    recorder = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _completed_worker))
    NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
        registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
    if missing_stop:
        (root / "tpe-supervised-exit.json").rename(root / "test-withheld-exit.json")
    before = _files(root)
    _forbid_writes(monkeypatch)
    repository.upsert_run({**run, FIELD: {"phase": "reserved"}})
    assert FIELD not in repository.get_run("run")
    if missing_stop:
        with pytest.raises((ValueError, OSError)):
            reserve_tpe_delivery(repository, tmp_path, "run")
        reserved = repository.get_run("run")[FIELD]
        assert reserved["phase"] == "verification_failed"
    else:
        reserved = reserve_tpe_delivery(repository, tmp_path, "run")
        assert reserved["phase"] == "reserved" and not reserved["delivery_authorized"]
        assert reserved["selection"]["selected_trial"] == 1
        assert reserved["charged_seconds"] >= reserved["source"]["charged_seconds"]
        assert reserved["remaining_seconds"] <= reserved["source"]["remaining_seconds"]
        assert reserved["reserved_epochs"] == 2
    repository.upsert_run({**run, FIELD: {"charged_seconds": 0}})
    assert repository.get_run("run")[FIELD] == reserved
    with pytest.raises(ValueError, match="already consumed"):
        reserve_tpe_delivery(repository, tmp_path, "run")
    assert _files(root) == before
    if missing_stop:
        return
    monkeypatch.undo()
    import torch

    from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery

    source_files = _files(root / "tpe")
    if fault in {"supervised", "supervised_crash", "supervised_commit", "supervised_failed", "supervised_canceled"}:
        from dsnnml.domain.cancellation import CancellationRequested
        from dsnnml.service.node_runner import NodeExecutionError
        from dsnnml.service.order_repository import ReadOnlyRunRepository
        from dsnnml.service.tpe_export_supervision import (
            TPEExportStopRecorder,
            inspect_export_settlement,
            inspect_export_stopped,
            load_export_reservation,
            settle_export_supervision,
        )

        stop = TPEExportStopRecorder(repository, request, order, reserved)
        runners = NodeRunnerRegistry()
        runners.register(FunctionNodeRunner("CNNFieldEncoder",
                         _export_worker_crashed if fault == "supervised_crash" else
                         _export_worker_commit_crashed if fault == "supervised_commit" else
                         _export_worker_failed if fault == "supervised_failed" else
                         _export_worker_canceled if fault == "supervised_canceled" else _export_worker))
        executor = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True)
        if fault != "supervised":
            with pytest.raises(CancellationRequested if fault == "supervised_canceled" else NodeExecutionError):
                executor.execute(runners, request, before_process_start=stop.arm, on_process_stopped=stop.record)
        else:
            output = executor.execute(runners, request, before_process_start=stop.arm, on_process_stopped=stop.record)
            assert output.outputs["phase"] == "exported"
        receipt = inspect_export_stopped(request, order, reserved)
        assert receipt["tree_exit_status"] == "observed_empty_owned_job"
        assert receipt["exitcode"] == (88 if fault == "supervised_crash" else 89 if fault == "supervised_commit" else 0)
        assert not receipt["timed_out"] and not receipt["publication_authorized"]
        assert load_export_reservation(ReadOnlyRunRepository(repository.db_path), request, order) == reserved
        state = repository.get_run("run")[FIELD]
        assert state["phase"] == {"supervised": "exported", "supervised_failed": "failed",
                                  "supervised_canceled": "canceled"}.get(fault, "executing")
        mode = {"interrupted": fault == "supervised_crash", "uncommitted": fault == "supervised_commit"}
        paths = [root / "tpe-export-supervision-start.json", root / "tpe-export-reserved.json",
                 root / "tpe-delivery/reservation.json", sorted((root / "tpe/journal").glob("[0-9]*.json"))[-1]]
        original_record = repository.get_run_with_order("run")
        for damaged in paths:
            original_bytes = damaged.read_bytes()
            for missing in (False, True):
                hidden = root / ("withheld-" + damaged.name)
                if missing:
                    damaged.rename(hidden)
                else:
                    damaged.write_bytes(b"invalid owned test evidence")
                try:
                    unchanged = _files(tmp_path)
                    with pytest.raises((ValueError, OSError)):
                        settle_export_supervision(repository, request, order, **mode)
                    assert _files(tmp_path) == unchanged
                    assert repository.get_run_with_order("run") == original_record
                    assert "tpe_export_settlement" not in repository.get_run("run")
                finally:
                    if missing:
                        hidden.rename(damaged)
                    else:
                        damaged.write_bytes(original_bytes)
        if fault == "supervised_crash":
            assert not (root / "tpe-delivery/terminal.json").exists()
            with pytest.raises((ValueError, OSError)):
                settle_export_supervision(repository, request, order)
            assert "tpe_export_settlement" not in repository.get_run("run")
            from dsnnml.service.tpe_export_supervision import inspect_interrupted_export

            before_audit = _files(tmp_path)
            report = inspect_interrupted_export(repository, request, order)
            assert _files(tmp_path) == before_audit
            assert report["phase"] == "interrupted" and report["artifacts"] is None
            assert report["terminal_sha256"] is None and report["execution_seconds_observed"] is None
            assert report["charged_seconds"] == reserved["charged_seconds"] + receipt["elapsed_seconds_upper_bound"]
            assert report["reserved_epochs"] == 2 and not report["publication_authorized"]
            saved, replayed = settle_export_supervision(repository, request, order, interrupted=True)
            assert saved == {**report, "settlement_performed": True} and not replayed
            assert settle_export_supervision(repository, request, order, interrupted=True) == (saved, True)
            assert repository.get_run("run")[FIELD]["phase"] == "executing"
            assert not (root / "tpe-delivery/terminal.json").exists()
            with pytest.raises((ValueError, OSError)):
                settle_export_supervision(repository, request, order)
        elif fault == "supervised_commit":
            from dsnnml.service.tpe_export_supervision import (
                inspect_interrupted_export,
                inspect_uncommitted_export,
            )

            assert (root / "tpe-delivery/terminal.json").is_file()
            with pytest.raises(ValueError):
                inspect_export_settlement(repository, request, order)
            with pytest.raises(ValueError):
                inspect_interrupted_export(repository, request, order)
            report = inspect_uncommitted_export(repository, request, order)
            assert report["phase"] == "commit_uncertain" and report["terminal_phase"] == "exported"
            assert report["charged_seconds"] == reserved["charged_seconds"] + receipt["elapsed_seconds_upper_bound"]
            assert not report["publication_authorized"]
            saved, replayed = settle_export_supervision(repository, request, order, uncommitted=True)
            assert saved == {**report, "settlement_performed": True} and not replayed
            assert settle_export_supervision(repository, request, order, uncommitted=True) == (saved, True)
            assert repository.get_run("run")[FIELD]["phase"] == "executing"
        else:
            assert receipt["elapsed_seconds_upper_bound"] >= state["execution_elapsed_seconds"]
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                before_audit = _files(tmp_path)
                report = inspect_export_settlement(repository, request, order)
                assert _files(tmp_path) == before_audit
                assert report["charged_seconds"] == reserved["charged_seconds"] + receipt["elapsed_seconds_upper_bound"]
                assert not report["settlement_performed"] and not report["publication_authorized"]
                saved, replayed = settle_export_supervision(repository, request, order)
                assert saved == {**report, "settlement_performed": True} and not replayed
                assert settle_export_supervision(repository, request, order) == (saved, True)
            repository.upsert_run({**repository.get_run("run"), "tpe_export_settlement": {"charged_seconds": 0}})
            assert repository.get_run("run")["tpe_export_settlement"] == saved
            for item in state["artifacts"].values():
                artifact = root / item["path"]
                original_artifact = artifact.read_bytes()
                artifact.write_bytes(b"altered exported artifact")
                try:
                    with pytest.raises(ValueError, match="artifact bytes"):
                        inspect_export_settlement(repository, request, order)
                finally:
                    artifact.write_bytes(original_artifact)
            assert settle_export_supervision(repository, request, order) == (saved, True)
        path = root / "tpe-export-reserved.json"
        original = path.read_bytes()
        path.write_text(json.dumps({**reserved, "charged_seconds": 0.}))
        with pytest.raises(ValueError):
            load_export_reservation(ReadOnlyRunRepository(repository.db_path), request, order)
        path.write_bytes(original)
        with pytest.raises(ValueError):
            TPEExportStopRecorder(repository, request, order, reserved).arm()
        with pytest.raises(ValueError, match="unused reserved"):
            execute_reserved_tpe_delivery(repository, tmp_path, "run")
        assert _files(root / "tpe") == source_files
        assert repository.get_run("run")["status"] == "running"
        if fault == "supervised":
            from dsnnml.service.tpe_publication import (
                TPEPublicationStopRecorder,
                inspect_publication_settlement,
                inspect_publication_stopped,
                load_published_tpe_delivery,
                publish_tpe_delivery,
                settle_publication_supervision,
            )

            export_files = _files(root / "tpe-delivery")
            if publication_fault == "publish_existing":
                (root / "onnx").mkdir()
                (root / "onnx/blackbox_step.onnx").write_bytes(b"preserve prior model")
            class CancelPublication:
                count = 0
                def raise_if_requested(self, point):
                    if point == "cnn_publish":
                        self.count += 1
                        if self.count == 2:
                            raise CancellationRequested("cancel file publication", point)
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                if publication_fault == "publish_commit":
                    original_upsert = repository._upsert_run
                    def fail_publication_commit(connection, info):
                        original_upsert(connection, info)
                        if info.get("tpe_publication", {}).get("phase") == "published":
                            raise OSError("publication commit failed")
                    patches.setattr(repository, "_upsert_run", fail_publication_commit)
                if publication_fault in {"publish_hard_exit", "publish_commit_exit",
                                         "publish_worker_failed", "publish_worker_canceled"}:
                    publication_runners = NodeRunnerRegistry()
                    publication_runners.register(FunctionNodeRunner("CNNFieldEncoder",
                        _publication_worker_crashed if publication_fault == "publish_hard_exit"
                        else _publication_worker_failed if publication_fault == "publish_worker_failed"
                        else _publication_worker_canceled if publication_fault == "publish_worker_canceled"
                        else _publication_worker_commit_crashed))
                    publication_stops = []
                    publication_owner = TPEPublicationStopRecorder(repository, request, order, saved)

                    def record_publication_stop(stopped):
                        publication_stops.append(stopped)
                        publication_owner.record(stopped)

                    with pytest.raises(CancellationRequested if publication_fault == "publish_worker_canceled" else NodeExecutionError):
                        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
                            publication_runners, request, before_process_start=publication_owner.arm,
                            on_process_stopped=record_publication_stop)
                    assert len(publication_stops) == 1
                    stopped = publication_stops[0]
                    assert not stopped["timed_out"]
                    assert stopped["tree"]["exitcode"] == (90 if publication_fault == "publish_hard_exit" else
                                                           91 if publication_fault == "publish_commit_exit" else 0)
                    files_before = _files(root)
                    current_before = repository.get_run("run")
                    audited = inspect_publication_stopped(ReadOnlyRunRepository(repository.db_path), request, order)
                    assert audited["tree_exit_status"] == "observed_empty_owned_job"
                    assert audited["charged_seconds"] == saved["charged_seconds"] + stopped["elapsed_seconds"]
                    assert audited["reserved_epochs"] == saved["reserved_epochs"]
                    assert not audited["settlement_performed"] and not audited["run_success_authorized"]
                    publication_mode = ("interrupted" if publication_fault == "publish_hard_exit" else
                                        "uncommitted" if publication_fault == "publish_commit_exit" else
                                        "canceled" if publication_fault == "publish_worker_canceled" else "failed")
                    for name in ("tpe-publication-source-bill.json", "tpe-publication-supervision-start.json",
                                 "tpe-publication-supervised-exit.json"):
                        path = root / name
                        original = path.read_bytes()
                        for missing in (False, True):
                            try:
                                if missing:
                                    path.unlink()
                                else:
                                    path.write_text("{}")
                                with pytest.raises((ValueError, OSError)):
                                    inspect_publication_stopped(ReadOnlyRunRepository(repository.db_path), request, order)
                                with pytest.raises((ValueError, OSError)):
                                    settle_publication_supervision(repository, request, order, mode=publication_mode)
                                assert "tpe_publication_settlement" not in repository.get_run("run")
                            finally:
                                path.write_bytes(original)
                    assert _files(root) == files_before
                    assert repository.get_run("run") == current_before
                    with pytest.raises((ValueError, OSError)):
                        settle_publication_supervision(repository, request, order)
                    assert "tpe_publication_settlement" not in repository.get_run("run")
                    report = inspect_publication_settlement(ReadOnlyRunRepository(repository.db_path), request, order,
                                                            mode=publication_mode)
                    assert report["phase"] == ("commit_uncertain" if publication_mode == "uncommitted" else publication_mode)
                    if publication_mode in {"failed", "canceled"}:
                        assert report["error_type"] == ("OSError" if publication_fault == "publish_worker_failed" else "CancellationRequested")
                        assert not (root / "onnx/blackbox_step.onnx").exists()
                        for key, invalid in (("charged_seconds", -1), ("remaining_seconds", -1),
                                             ("reserved_epochs", -1), ("publication_elapsed_seconds", True),
                                             ("artifacts_may_exist", 1), ("run_id", "other")):
                            bad_run = {**current_before, "tpe_publication": {**current_before["tpe_publication"], key: invalid}}
                            try:
                                with repository._connect() as connection:
                                    connection.execute("BEGIN IMMEDIATE")
                                    repository._upsert_run(connection, bad_run)
                                with pytest.raises(ValueError):
                                    settle_publication_supervision(repository, request, order, mode=publication_mode)
                                assert "tpe_publication_settlement" not in repository.get_run("run")
                            finally:
                                with repository._connect() as connection:
                                    connection.execute("BEGIN IMMEDIATE")
                                    repository._upsert_run(connection, current_before)
                    assert report["charged_seconds"] == audited["charged_seconds"]
                    publication_bill, existed = settle_publication_supervision(repository, request, order, mode=publication_mode)
                    assert not existed
                    assert settle_publication_supervision(repository, request, order, mode=publication_mode) == (publication_bill, True)
                    repository.upsert_run({**repository.get_run("run"), "tpe_publication_settlement": {"phase": "unused"}})
                    assert repository.get_run("run")["tpe_publication_settlement"] == publication_bill
                    assert repository.get_run("run")["tpe_publication"] == current_before["tpe_publication"]
                    with pytest.raises(ValueError):
                        publication_owner.arm()
                    with pytest.raises(ValueError):
                        publication_owner.record(stopped)
                elif publication_fault:
                    error_type = (CancellationRequested if publication_fault == "publish_cancel" else
                                  OSError if publication_fault == "publish_commit" else ValueError)
                    with pytest.raises(error_type):
                        publish_tpe_delivery(repository, tmp_path, "run",
                            cancellation_token=CancelPublication() if publication_fault == "publish_cancel" else None)
                else:
                    if worker_publication:
                        publication_runners = NodeRunnerRegistry()
                        publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", _publication_worker))
                        owner = TPEPublicationStopRecorder(repository, request, order, saved)
                        published = NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
                            publication_runners, request, before_process_start=owner.arm, on_process_stopped=owner.record)
                        assert (published.component, published.node_id, published.stage_id) == (
                            "CNNFieldEncoder", request.envelope.node_id, request.envelope.stage_id)
                        # Registry-owned identity is absent from raw runner/reloaded payloads.
                        published = replace(published)
                        publication_report = inspect_publication_settlement(ReadOnlyRunRepository(repository.db_path), request, order)
                        assert publication_report["phase"] == "published"
                        assert publication_report["exitcode"] == 0 and not publication_report["run_success_authorized"]
                        original_upsert = repository._upsert_run

                        def fail_settlement_commit(connection, info):
                            original_upsert(connection, info)
                            if "tpe_publication_settlement" in info:
                                raise OSError("publication settlement commit failed")

                        with monkeypatch.context() as commit_patch:
                            commit_patch.setattr(repository, "_upsert_run", fail_settlement_commit)
                            with pytest.raises(OSError, match="settlement commit failed"):
                                settle_publication_supervision(repository, request, order)
                        assert "tpe_publication_settlement" not in repository.get_run("run")
                        publication_bill, existed = settle_publication_supervision(repository, request, order)
                        assert not existed and publication_bill == {**publication_report, "settlement_performed": True}
                        assert settle_publication_supervision(repository, request, order) == (publication_bill, True)
                    elif concurrent_publication:
                        from concurrent.futures import ThreadPoolExecutor
                        from threading import Barrier

                        from dsnnml.service.order_repository import OrderConflictError

                        barrier = Barrier(2)

                        class RacingRepository(ProductionOrderRepository):
                            first = True

                            def get_run_with_order(self, run_id):
                                value = super().get_run_with_order(run_id)
                                if self.first:
                                    self.first = False
                                    barrier.wait(timeout=10)
                                return value

                        def publish_once():
                            return publish_tpe_delivery(RacingRepository(tmp_path), tmp_path, "run")

                        successes, conflicts = [], []
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            futures = [pool.submit(publish_once) for _ in range(2)]
                            for future in futures:
                                try:
                                    successes.append(future.result(timeout=30))
                                except OrderConflictError as error:
                                    conflicts.append(error)
                        assert len(successes) == len(conflicts) == 1
                        published = successes[0]
                    else:
                        published = publish_tpe_delivery(repository, tmp_path, "run")
                    published.output_artifacts["predictions"].validate()
                    assert published.outputs["summary"]["hpo"]["selected_trial"] == 1
                    assert (root / "onnx/blackbox_step.onnx").read_bytes() == (
                        root / state["artifacts"]["model"]["path"]).read_bytes()
                    assert json.loads((root / "card.json").read_text())["artifacts"]["report"] == str(root / "cnn/report.json")
            publication = repository.get_run("run")["tpe_publication"]
            assert publication["phase"] == ("published" if not publication_fault else
                                             "canceled" if publication_fault in {"publish_cancel", "publish_worker_canceled"} else
                                             "publishing" if publication_fault in {
                                                 "publish_commit", "publish_hard_exit", "publish_commit_exit"} else "failed")
            if publication_fault == "publish_existing":
                assert (root / "onnx/blackbox_step.onnx").read_bytes() == b"preserve prior model"
            elif publication_fault == "publish_cancel":
                assert not (root / "onnx/blackbox_step.onnx").exists()
            elif publication_fault in {"publish_commit", "publish_commit_exit"}:
                assert (root / "tpe-publication.json").is_file()
            elif publication_fault == "publish_hard_exit":
                assert (root / "onnx/blackbox_step.onnx").is_file()
                assert not (root / "cnn/cnn_field.pt").exists()
                assert not (root / "tpe-publication.json").exists()
            readonly = ReadOnlyRunRepository(repository.db_path)
            snapshot = _files(root)
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                if publication_fault:
                    with pytest.raises(ValueError, match="committed published"):
                        load_published_tpe_delivery(readonly, tmp_path, "run")
                else:
                    loaded = load_published_tpe_delivery(readonly, tmp_path, "run")
                    assert loaded == published
                    for item in publication["artifacts"].values():
                        target = root / item["path"]
                        original = target.read_bytes()
                        try:
                            target.write_bytes(b"corrupt publication artifact")
                            with pytest.raises(ValueError, match="artifact bytes"):
                                load_published_tpe_delivery(readonly, tmp_path, "run")
                        finally:
                            target.write_bytes(original)
                    receipt_path = root / "tpe-publication.json"
                    original = receipt_path.read_bytes()
                    try:
                        receipt_path.write_text("{}")
                        with pytest.raises(ValueError, match="receipt differs"):
                            load_published_tpe_delivery(readonly, tmp_path, "run")
                        receipt_path.unlink()
                        with pytest.raises((ValueError, OSError)):
                            load_published_tpe_delivery(readonly, tmp_path, "run")
                    finally:
                        receipt_path.write_bytes(original)
            assert _files(root) == snapshot
            assert repository.get_run("run")["tpe_publication"] == publication
            repository.upsert_run({**repository.get_run("run"), "tpe_publication": {"phase": "unused"}})
            assert repository.get_run("run")["tpe_publication"] == publication
            with pytest.raises(ValueError, match="already consumed"):
                publish_tpe_delivery(repository, tmp_path, "run")
            assert _files(root / "tpe-delivery") == export_files
            assert repository.get_run("run")["status"] == "running"
        if root_completion:
            from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run

            snapshot = _files(root)
            final, reused = complete_tpe_run(repository, tmp_path, "run")
            assert not reused and final["status"] == "succeeded"
            assert final["attempt"] == 1 and not final["source_job_id"]
            assert final["tpe_completion"]["evidence"]["charged_seconds"] == publication_bill["charged_seconds"]
            assert final["acceptance_status"] == "not_requested"
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                assert load_completed_tpe_run(ReadOnlyRunRepository(repository.db_path), tmp_path, "run")["run"] == final
                assert complete_tpe_run(repository, tmp_path, "run") == (final, True)
            assert {name: data for name, data in _files(root).items()
                    if not name.replace("\\", "/").startswith("tpe-completion/")} == snapshot
            return
        from dsnnml.service.tpe_delivery_reservation import _delivery_source

        mode = {"interrupted": fault == "supervised_crash", "uncommitted": fault == "supervised_commit"}
        # Simulate owner-closed outcomes only to audit old evidence, not to prove
        # that this test implemented final publication or a successful Run.
        for status in ("failed", "canceled"):
            closed = {**repository.get_run("run"), "status": status}
            repository.upsert_run(closed)
            (root / "status.json").write_text(json.dumps(closed))
            assert settle_export_supervision(repository, request, order, **mode) == (saved, True)
            assert load_export_reservation(ReadOnlyRunRepository(repository.db_path), request, order) == reserved
            if fault == "supervised" and not publication_fault:
                with monkeypatch.context() as patches:
                    _forbid_writes(patches)
                    assert load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run") == published
            with pytest.raises(ValueError):
                _delivery_source(repository, tmp_path, "run", None)
            with pytest.raises(ValueError):
                reserve_tpe_delivery(repository, tmp_path, "run")
            with pytest.raises(ValueError):
                execute_reserved_tpe_delivery(repository, tmp_path, "run")
        with pytest.raises(ValueError, match="owning completion"):
            repository.upsert_run({**repository.get_run("run"), "status": "succeeded"})
        if (fault in {"supervised_crash", "supervised_commit", "supervised_failed", "supervised_canceled"}
                or publication_fault in {"publish_hard_exit", "publish_commit_exit", "publish_worker_failed", "publish_worker_canceled"}
                or worker_publication):
            from dsnnml.service.tpe_delivery_recovery import (
                inspect_delivery_recovery,
                load_prepared_delivery_recovery,
                prepare_delivery_recovery,
                reserve_delivery_recovery,
            )
            from dsnnml.service.tpe_retry_authority import inspect_tpe_retry_authority
            from tests.service.test_tpe_retry_registration import child

            source_run = {**repository.get_run("run"), "status": "failed"}
            repository.upsert_run(source_run)
            (root / "status.json").write_text(json.dumps(source_run))
            source = repository.get_run_with_order("run")
            proposal = {key: value for key, value in child(source, "delivery").items() if not key.startswith("tpe_")}
            registered, existed = repository.reserve_retry(source=source, initial_run=proposal)
            assert not existed
            child_id = registered["job_id"]
            child_run = {**registered, "status": "running"}
            repository.upsert_run(child_run)
            child_root = tmp_path / child_id
            child_root.mkdir()
            (child_root / "order.json").write_text(json.dumps(order))
            (child_root / "status.json").write_text(json.dumps(child_run))
            files = (_files(root), _files(child_root))
            records = (repository.get_run("run"), repository.get_run(child_id))
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                recovery = inspect_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                expected_bill = source_run.get("tpe_publication_settlement", source_run["tpe_export_settlement"])
                assert recovery["charged_seconds"] == expected_bill["charged_seconds"]
                assert recovery["reserved_epochs"] == expected_bill["reserved_epochs"]
                assert recovery["selection"]["selected_trial"] == 1
                assert not recovery["recovery_authorized"] and not recovery["training_performed"]
                with pytest.raises(ValueError, match="separate delivery recovery"):
                    inspect_tpe_retry_authority(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                bad_child = {**child_run, "source_job_id": "unrelated"}
                repository.upsert_run(bad_child)
                (child_root / "status.json").write_text(json.dumps(bad_child))
                try:
                    with pytest.raises(ValueError, match="direct same-order|lineage authority is missing"):
                        inspect_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                finally:
                    repository.upsert_run(child_run)
                    (child_root / "status.json").write_text(json.dumps(child_run))
                bill_field = "tpe_publication_settlement" if "tpe_publication" in source_run else "tpe_export_settlement"
                without_bill = {key: value for key, value in source_run.items() if key != bill_field}
                try:
                    with repository._connect() as connection:
                        connection.execute("BEGIN IMMEDIATE")
                        repository._upsert_run(connection, without_bill)
                    with pytest.raises(ValueError, match="persisted"):
                        inspect_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                finally:
                    with repository._connect() as connection:
                        connection.execute("BEGIN IMMEDIATE")
                        repository._upsert_run(connection, source_run)
            assert (_files(root), _files(child_root)) == files
            assert (repository.get_run("run"), repository.get_run(child_id)) == records
            if preparation_stage == "verification":
                _assert_stopped_preparation_worker(repository, order, tmp_path, child_id, preparation_stage,
                                                  failed=preparation_failed, recover=preparation_recover, success=preparation_success,
                                                  fail_import=fail_supervised_import, export_fault=sealed_export_fault,
                                                  publication_fault=sealed_publication_fault, recover_delivery=recover_sealed_delivery)
                return
            with monkeypatch.context() as patches:
                _forbid_writes(patches)
                recovery_reserved = reserve_delivery_recovery(repository, tmp_path, "run", child_id)
                assert recovery_reserved["phase"] == "reserved" and not recovery_reserved["recovery_authorized"]
                assert recovery_reserved["evidence"] == recovery
                assert recovery_reserved["charged_seconds"] == recovery["charged_seconds"] + recovery_reserved["verification_elapsed_seconds"]
                assert recovery_reserved["remaining_seconds"] < recovery["remaining_seconds"]
                assert recovery_reserved["reserved_epochs"] == recovery["reserved_epochs"]
                with pytest.raises(ValueError, match="already consumed"):
                    reserve_delivery_recovery(repository, tmp_path, "run", child_id)
                repository.upsert_run({**repository.get_run(child_id), "tpe_delivery_recovery": {"phase": "unused"}})
                assert repository.get_run(child_id)["tpe_delivery_recovery"] == recovery_reserved
                assert (_files(root), _files(child_root)) == files
                assert repository.get_run("run") == records[0]
                if import_fault:
                    attempt = child_root / "tpe-delivery-recovery"
                    if import_fault == "import_existing":
                        attempt.mkdir()
                        (attempt / "sentinel").write_bytes(b"preserve prior directory")
                    class CancelImport:
                        def raise_if_requested(self, point):
                            if point == "hpo_checkpoint_import":
                                raise CancellationRequested("cancel owned checkpoint copy", point)
                    with monkeypatch.context() as import_patch:
                        if import_fault == "import_commit":
                            original_upsert = repository._upsert_run
                            def fail_import_commit(connection, info):
                                original_upsert(connection, info)
                                if info["tpe_delivery_recovery"]["phase"] != "preparing":
                                    raise OSError("import settlement failed")
                            import_patch.setattr(repository, "_upsert_run", fail_import_commit)
                        with pytest.raises(CancellationRequested if import_fault == "import_cancel" else OSError):
                            prepare_delivery_recovery(repository, tmp_path, "run", child_id,
                                cancellation_token=CancelImport() if import_fault == "import_cancel" else None)
                    result = repository.get_run(child_id)["tpe_delivery_recovery"]
                    assert result["phase"] == ("preparing" if import_fault == "import_commit" else "preparation_failed")
                    if import_fault == "import_existing":
                        assert _files(attempt) == {"sentinel": b"preserve prior directory"}
                        assert not result["artifacts_may_exist"]
                    assert _files(root) == files[0]
                    with pytest.raises(ValueError, match="committed prepared"):
                        load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                    with pytest.raises(ValueError, match="unused reservation"):
                        prepare_delivery_recovery(repository, tmp_path, "run", child_id)
                    return
                if preparation_stage == "preparation":
                    _assert_stopped_preparation_worker(repository, order, tmp_path, child_id, preparation_stage,
                                                      failed=preparation_failed, recover=preparation_recover, success=preparation_success,
                                                      fail_import=fail_supervised_import)
                    return
                imported = prepare_delivery_recovery(repository, tmp_path, "run", child_id)
                assert imported["phase"] == "prepared" and not imported["recovery_authorized"]
                assert imported["charged_seconds"] == recovery_reserved["charged_seconds"] + imported["preparation_elapsed_seconds"]
                assert imported["reserved_epochs"] == recovery_reserved["reserved_epochs"]
                assert imported["imported_checkpoint"]["import_verified"]
                assert imported["imported_checkpoint"]["checkpoint"] == recovery["selection"]["selected_receipt"]["checkpoint"]
                assert imported["imported_checkpoint"]["progress"]["completed_epoch"] == 2
                assert (child_root / imported["target_trial"] / "checkpoints/in_progress").is_dir()
                assert _files(root) == files[0]
                assert repository.get_run("run") == records[0]
                with pytest.raises(ValueError, match="unused reservation"):
                    prepare_delivery_recovery(repository, tmp_path, "run", child_id)
                child_files = _files(child_root)
                assert load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id) == imported
                targets = [path for path in (child_root / "tpe-delivery-recovery").rglob("*") if path.is_file()]
                assert len(targets) == 3  # Reservation, pointer manifest, checkpoint tensors.
                for path in targets:
                    original = path.read_bytes()
                    for missing in (False, True):
                        try:
                            if missing:
                                path.unlink()
                            else:
                                path.write_bytes(b"invalid prepared evidence")
                            with pytest.raises((ValueError, OSError)):
                                load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                        finally:
                            path.write_bytes(original)
                assert _files(child_root) == child_files
                from dsnnml.service import tpe_delivery_recovery as recovery_module

                progress_reader = recovery_module.cnn_progress
                calls = []
                def change_source_after_last_tensor_check(*args, **kwargs):
                    progress = progress_reader(*args, **kwargs)
                    if args[2].runtime.run_id == child_id:
                        calls.append(True)
                        if len(calls) == 2:
                            repository.upsert_run({**records[0], "status": "canceled"})
                    return progress
                try:
                    with monkeypatch.context() as race_patch:
                        race_patch.setattr(recovery_module, "cnn_progress", change_source_after_last_tensor_check)
                        with pytest.raises(ValueError, match="prepared evidence changed"):
                            load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                    assert len(calls) == 2
                finally:
                    repository.upsert_run(records[0])
                assert _files(child_root) == child_files and _files(root) == files[0]
                assert repository.get_run(child_id)["tpe_delivery_recovery"] == imported
                child_before = repository.get_run(child_id)
                for key, invalid in (("charged_seconds", -1), ("reserved_epochs", -1), ("target_trial", "../unrelated")):
                    try:
                        with repository._connect() as connection:
                            connection.execute("BEGIN IMMEDIATE")
                            repository._upsert_run(connection, {**child_before, "tpe_delivery_recovery": {**imported, key: invalid}})
                        with pytest.raises(ValueError, match="prepared state differs"):
                            load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", child_id)
                    finally:
                        with repository._connect() as connection:
                            connection.execute("BEGIN IMMEDIATE")
                            repository._upsert_run(connection, child_before)
                assert _files(child_root) == child_files
            from dsnnml.service.tpe_delivery_recovery_execution import execute_delivery_recovery

            if recovery_worker:
                from dsnnml.service.tpe_delivery_recovery_supervision import (
                    INTENT,
                    SNAPSHOT,
                    STOP,
                    TPERecoveryExportStopRecorder,
                    inspect_recovery_export_settlement,
                    inspect_recovery_export_stopped,
                    load_recovery_export_prepared,
                    settle_recovery_export_supervision,
                )

                context = prepare_tpe_order(order, child_root, child_id)["context"]
                child_request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
                owner = TPERecoveryExportStopRecorder(repository, child_request, order, imported)
                runners = NodeRunnerRegistry()
                runners.register(FunctionNodeRunner("CNNFieldEncoder",
                    _recovery_export_worker_crashed if recovery_worker == "recovery_worker_crash" else
                    _recovery_export_worker_failed if recovery_worker == "recovery_worker_failed" else
                    _recovery_export_worker_canceled if recovery_worker == "recovery_worker_canceled" else
                    _recovery_export_worker_commit_crashed if recovery_worker == "recovery_worker_commit" else _recovery_export_worker))
                executor = NodeProcessExecutor(timeout_seconds=40, require_parent_death_containment=True)
                if recovery_worker != "recovery_worker":
                    with pytest.raises(CancellationRequested if recovery_worker == "recovery_worker_canceled" else NodeExecutionError):
                        executor.execute(runners, child_request, before_process_start=owner.arm, on_process_stopped=owner.record)
                else:
                    output = executor.execute(runners, child_request, before_process_start=owner.arm, on_process_stopped=owner.record)
                    assert output.outputs["phase"] == "exported"
                stopped = inspect_recovery_export_stopped(child_request, order, imported)
                assert stopped["tree_exit_status"] == "observed_empty_owned_job" and not stopped["timed_out"]
                assert stopped["exitcode"] == (92 if recovery_worker == "recovery_worker_crash" else
                                               93 if recovery_worker == "recovery_worker_commit" else 0)
                assert not stopped["publication_authorized"]
                assert load_recovery_export_prepared(ReadOnlyRunRepository(repository.db_path), child_request, order) == imported
                state = repository.get_run(child_id)["tpe_delivery_recovery"]
                expected_phase = ("exported" if recovery_worker == "recovery_worker" else
                                  "failed" if recovery_worker == "recovery_worker_failed" else
                                  "canceled" if recovery_worker == "recovery_worker_canceled" else "executing")
                assert state["phase"] == expected_phase
                snapshot = _files(child_root)
                settlement_mode = ("interrupted" if recovery_worker == "recovery_worker_crash" else
                                   "uncommitted" if recovery_worker == "recovery_worker_commit" else "complete")
                if settlement_mode != "complete":
                    with pytest.raises((ValueError, OSError)):
                        settle_recovery_export_supervision(repository, child_request, order)
                    assert "tpe_recovery_export_settlement" not in repository.get_run(child_id)
                with monkeypatch.context() as inspection_patch:
                    _forbid_writes(inspection_patch)
                    report = inspect_recovery_export_settlement(ReadOnlyRunRepository(repository.db_path), child_request, order,
                                                                mode=settlement_mode)
                assert report["phase"] == ("commit_uncertain" if settlement_mode == "uncommitted" else
                                           "interrupted" if settlement_mode == "interrupted" else expected_phase)
                assert report["charged_seconds"] == imported["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
                assert report["reserved_epochs"] == imported["reserved_epochs"]
                assert not report["publication_authorized"] and not report["settlement_performed"]
                assert _files(child_root) == snapshot
                bill, existed = settle_recovery_export_supervision(repository, child_request, order, mode=settlement_mode)
                assert not existed and bill == {**report, "settlement_performed": True}
                assert settle_recovery_export_supervision(repository, child_request, order, mode=settlement_mode) == (bill, True)
                repository.upsert_run({**repository.get_run(child_id), "tpe_recovery_export_settlement": {"phase": "unused"}})
                assert repository.get_run(child_id)["tpe_recovery_export_settlement"] == bill
                assert repository.get_run(child_id)["tpe_delivery_recovery"] == state
                for item in (report["artifacts"] or {}).values():
                    path = child_root / item["path"]
                    original = path.read_bytes()
                    try:
                        path.write_bytes(b"corrupt recovery artifact")
                        with pytest.raises(ValueError, match="artifact bytes"):
                            inspect_recovery_export_settlement(ReadOnlyRunRepository(repository.db_path), child_request, order,
                                                               mode=settlement_mode)
                    finally:
                        path.write_bytes(original)
                for name in (SNAPSHOT, INTENT, STOP):
                    path = child_root / name
                    original = path.read_bytes()
                    for missing in (False, True):
                        try:
                            if missing:
                                path.unlink()
                            else:
                                path.write_text("{}")
                            with pytest.raises((ValueError, OSError)):
                                inspect_recovery_export_stopped(child_request, order, imported)
                        finally:
                            path.write_bytes(original)
                assert _files(child_root) == snapshot
                assert _files(root) == files[0] and repository.get_run(child_id)["status"] == "running"
                with pytest.raises(ValueError):
                    owner.arm()
                with pytest.raises(ValueError):
                    owner.record({})
                with pytest.raises(ValueError, match="unused prepared"):
                    execute_delivery_recovery(repository, tmp_path, "run", child_id)
                # Simulated owner closure audits historical evidence, not final Run success.
                for closed_status in ("failed", "canceled"):
                    closed = {**repository.get_run(child_id), "status": closed_status}
                    repository.upsert_run(closed)
                    (child_root / "status.json").write_text(json.dumps(closed))
                    with monkeypatch.context() as historical_patch:
                        _forbid_writes(historical_patch)
                        assert inspect_recovery_export_settlement(ReadOnlyRunRepository(repository.db_path), child_request, order,
                                                                   mode=settlement_mode) == report
                        assert settle_recovery_export_supervision(repository, child_request, order, mode=settlement_mode) == (bill, True)
                    with pytest.raises(ValueError):
                        inspect_delivery_recovery(repository, tmp_path, "run", child_id)
                    with pytest.raises(ValueError):
                        reserve_delivery_recovery(repository, tmp_path, "run", child_id)
                    with pytest.raises(ValueError):
                        prepare_delivery_recovery(repository, tmp_path, "run", child_id)
                    with pytest.raises(ValueError):
                        execute_delivery_recovery(repository, tmp_path, "run", child_id)
                with pytest.raises(ValueError, match="owning completion"):
                    repository.upsert_run({**repository.get_run(child_id), "status": "succeeded"})
                # Restore the fixture's running state before testing publication admission.
                running = {**repository.get_run(child_id), "status": "running"}
                repository.upsert_run(running)
                (child_root / "status.json").write_text(json.dumps(running))
                if multi_source:
                    if multi_publication:
                        export_bill = bill
                        recovery_snapshot = _files(child_root / "tpe-delivery-recovery")
                        failed_owner = TPEPublicationStopRecorder(repository, child_request, order, export_bill)
                        failed_runners = NodeRunnerRegistry()
                        source_worker = {"failed": _publication_worker_failed,
                                         "interrupted": _publication_worker_crashed,
                                         "uncommitted": _publication_worker_commit_crashed}[publication_source_mode]
                        failed_runners.register(FunctionNodeRunner("CNNFieldEncoder", source_worker))
                        with pytest.raises(NodeExecutionError):
                            NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
                                failed_runners, child_request, before_process_start=failed_owner.arm,
                                on_process_stopped=failed_owner.record)
                        assert repository.get_run(child_id)["tpe_publication"]["phase"] == (
                            "failed" if publication_source_mode == "failed" else "publishing")
                        assert repository.get_run(child_id)["status"] == "running"
                        assert (child_root / "tpe-publication.json").exists() == (publication_source_mode == "uncommitted")
                        with pytest.raises(ValueError):
                            load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id)
                        with pytest.raises((ValueError, OSError)):
                            settle_publication_supervision(repository, child_request, order)
                        assert "tpe_publication_settlement" not in repository.get_run(child_id)
                        bill, existed = settle_publication_supervision(repository, child_request, order,
                                                                      mode=publication_source_mode)
                        expected_phase = "commit_uncertain" if publication_source_mode == "uncommitted" else publication_source_mode
                        assert not existed and bill["phase"] == expected_phase
                        assert bill["error_type"] == ("OSError" if publication_source_mode == "failed" else None)
                        assert bill["exitcode"] == {"failed": 0, "interrupted": 90, "uncommitted": 91}[publication_source_mode]
                        assert bill["tree_exit_status"] == "observed_empty_owned_job" and not bill["timed_out"]
                        assert bill["charged_seconds"] == export_bill["charged_seconds"] + bill["elapsed_seconds_upper_bound"]
                        assert bill["charged_seconds"] > export_bill["charged_seconds"]
                        assert bill["reserved_epochs"] == 2 and not bill["run_success_authorized"]
                        assert settle_publication_supervision(repository, child_request, order,
                                                              mode=publication_source_mode) == (bill, True)
                        assert _files(child_root / "tpe-delivery-recovery") == recovery_snapshot
                        assert (child_root / "onnx/blackbox_step.onnx").exists() == (publication_source_mode != "failed")
                    parent_run = {**repository.get_run(child_id), "status": "failed"}
                    repository.upsert_run(parent_run)
                    (child_root / "status.json").write_text(json.dumps(parent_run))
                    parent = repository.get_run_with_order(child_id)
                    proposal = {key: value for key, value in child(parent, "next-delivery").items() if not key.startswith("tpe_")}
                    registered, existed = repository.reserve_retry(source=parent, initial_run=proposal)
                    assert not existed and registered["attempt"] == 3
                    next_id = registered["job_id"]
                    next_run = {**registered, "status": "running"}
                    repository.upsert_run(next_run)
                    next_root = tmp_path / next_id
                    next_root.mkdir()
                    (next_root / "order.json").write_text(json.dumps(order))
                    (next_root / "status.json").write_text(json.dumps(next_run))
                    ancestors = (_files(root), _files(child_root))
                    evidence = inspect_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id, next_id)
                    assert evidence["bill_kind"] == ("publication" if multi_publication else "recovery_export")
                    assert evidence["search_run_id"] == "run" and evidence["source_run_id"] == child_id
                    assert evidence["source_checkpoint_path"] == imported["target_trial"]
                    assert evidence["selection"] == imported["evidence"]["selection"]
                    assert evidence["charged_seconds"] == bill["charged_seconds"]
                    assert not (child_root / "tpe/journal").exists()
                    with pytest.raises(ValueError, match="separate delivery recovery"):
                        inspect_tpe_retry_authority(repository, tmp_path, child_id, next_id)
                    reserved_next = reserve_delivery_recovery(repository, tmp_path, child_id, next_id)
                    assert reserved_next["charged_seconds"] == bill["charged_seconds"] + reserved_next["verification_elapsed_seconds"]
                    prepared_next = prepare_delivery_recovery(repository, tmp_path, child_id, next_id)
                    assert prepared_next["reserved_epochs"] == bill["reserved_epochs"] == 2
                    assert prepared_next["charged_seconds"] == reserved_next["charged_seconds"] + prepared_next["preparation_elapsed_seconds"]
                    assert prepared_next["imported_checkpoint"] == imported["imported_checkpoint"]
                    assert load_prepared_delivery_recovery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id, next_id) == prepared_next
                    next_context = prepare_tpe_order(order, next_root, next_id)["context"]
                    next_request = NodeExecutionRequest(f"{next_id}:{next_context.stage_id}:{next_context.node_id}",
                                                        next_context.envelope, next_context.runtime)
                    next_owner = TPERecoveryExportStopRecorder(repository, next_request, order, prepared_next)
                    next_runners = NodeRunnerRegistry()
                    next_runners.register(FunctionNodeRunner("CNNFieldEncoder", _recovery_export_worker))
                    NodeProcessExecutor(timeout_seconds=120, require_parent_death_containment=True).execute(
                        next_runners, next_request, before_process_start=next_owner.arm, on_process_stopped=next_owner.record)
                    assert repository.get_run(next_id)["tpe_delivery_recovery"]["phase"] == "exported"
                    next_bill, existed = settle_recovery_export_supervision(repository, next_request, order)
                    assert not existed and next_bill["phase"] == "exported"
                    assert next_bill["charged_seconds"] > prepared_next["charged_seconds"] > bill["charged_seconds"]
                    assert next_bill["reserved_epochs"] == 2 and not next_bill["publication_authorized"]
                    assert _files(root) == ancestors[0] and _files(child_root) == ancestors[1]
                    assert repository.get_run(next_id)["status"] == "running"
                    # Publication spends only the remaining original 300-second budget.
                    before_publication = _files(next_root / "tpe-delivery-recovery")
                    next_publication_owner = TPEPublicationStopRecorder(repository, next_request, order, next_bill)
                    next_publication_runners = NodeRunnerRegistry()
                    next_publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", _publication_worker))
                    delivered = NodeProcessExecutor(timeout_seconds=300, require_parent_death_containment=True).execute(
                        next_publication_runners, next_request, before_process_start=next_publication_owner.arm,
                        on_process_stopped=next_publication_owner.record)
                    delivered.output_artifacts["predictions"].validate()
                    assert delivered.outputs["summary"]["hpo"]["selected_trial"] == 1
                    published = repository.get_run(next_id)["tpe_publication"]
                    assert published["phase"] == "published"
                    assert published["artifacts"]["model"]["path"] == "onnx/blackbox_step.onnx"
                    assert published["artifacts"]["checkpoint"]["path"] == "cnn/cnn_field.pt"
                    assert published["charged_seconds"] == next_bill["charged_seconds"] + published["publication_elapsed_seconds"]
                    final_bill, existed = settle_publication_supervision(repository, next_request, order)
                    assert not existed and final_bill["phase"] == "published" and final_bill["reserved_epochs"] == 2
                    assert final_bill["charged_seconds"] == next_bill["charged_seconds"] + final_bill["elapsed_seconds_upper_bound"]
                    assert final_bill["remaining_seconds"] == pytest.approx(max(0., 300. - final_bill["charged_seconds"]))
                    assert not final_bill["run_success_authorized"]
                    snapshot = _files(next_root)
                    from dsnnml.service import cnn_execution

                    numerical_calls = []
                    original_execute = cnn_execution.execute_cnn_field

                    def counted_audit(context, *args, **kwargs):
                        numerical_calls.append(context.runtime.run_id)
                        return original_execute(context, *args, **kwargs)

                    with monkeypatch.context() as audit_patch:
                        audit_patch.setattr(cnn_execution, "execute_cnn_field", counted_audit)
                        loaded = load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, next_id)
                    # Baseline was 272 calls for only three candidate locations.
                    assert 3 <= len(numerical_calls) <= 64
                    assert loaded.to_transport_dict() == replace(delivered).to_transport_dict()
                    from dsnnml.service import tpe_delivery_audit

                    cached_calls = len(numerical_calls)
                    with monkeypatch.context() as fallback_patch:
                        # A tiny diagnostic cap models an unavailable optional
                        # cache without allocating a large directory or file.
                        fallback_patch.setattr(tpe_delivery_audit, "_MAX_ENTRIES", 1)
                        fallback_patch.setattr(cnn_execution, "execute_cnn_field", counted_audit)
                        fallback = load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, next_id)
                        assert fallback.to_transport_dict() == loaded.to_transport_dict()
                        assert len(numerical_calls) - cached_calls > 64
                        pointer = root / "tpe" / recovery["selection"]["selected_receipt"]["checkpoint"]["path"]
                        original_pointer = pointer.read_bytes()
                        try:
                            pointer.write_bytes(b"invalid required checkpoint evidence")
                            with pytest.raises(ValueError):
                                load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, next_id)
                        finally:
                            pointer.write_bytes(original_pointer)
                    assert _files(next_root) == snapshot and _files(next_root / "tpe-delivery-recovery") == before_publication
                    assert _files(root) == ancestors[0] and _files(child_root) == ancestors[1]
                    assert repository.get_run(next_id)["status"] == "running"
                    return
                if recovery_worker != "recovery_worker":
                    with pytest.raises(ValueError, match="settled complete export"):
                        publish_tpe_delivery(repository, tmp_path, child_id)
                    assert "tpe_publication" not in repository.get_run(child_id)
                    return
                # Even an otherwise valid second ledger must not choose a cheaper source.
                with repository._connect() as connection:
                    repository._upsert_run(connection, {**running, "tpe_export_settlement": saved})
                try:
                    with pytest.raises(ValueError, match="exactly one"):
                        publish_tpe_delivery(repository, tmp_path, child_id)
                finally:
                    with repository._connect() as connection:
                        repository._upsert_run(connection, running)
                recovery_files = _files(child_root / "tpe-delivery-recovery")
                if recovery_source_fault:
                    from dsnnml.service import tpe_publication
                    from dsnnml.service.order_repository import AuthorityChangedError

                    source_before = repository.get_run("run")
                    def change_source():
                        repository.upsert_run({**source_before, "status": "canceled"})
                    class ChangeBeforeClaim:
                        def raise_if_requested(self, point):
                            if point == "tpe_before_publication_claim":
                                change_source()
                    original_publish = tpe_publication.publish_json
                    def change_after_receipt(path, value):
                        original_publish(path, value)
                        if path.name == "tpe-publication.json":
                            change_source()
                    try:
                        with monkeypatch.context() as source_patch:
                            _forbid_writes(source_patch)
                            if recovery_source_fault == "recovery_source_commit":
                                source_patch.setattr(tpe_publication, "publish_json", change_after_receipt)
                            with pytest.raises(AuthorityChangedError):
                                publish_tpe_delivery(repository, tmp_path, child_id,
                                    cancellation_token=ChangeBeforeClaim() if recovery_source_fault == "recovery_source_claim" else None)
                        assert repository.get_run("run")["status"] == "canceled"
                        if recovery_source_fault == "recovery_source_claim":
                            assert "tpe_publication" not in repository.get_run(child_id)
                            assert not (child_root / "tpe-publication.json").exists()
                        else:
                            assert repository.get_run(child_id)["tpe_publication"]["phase"] == "publishing"
                            assert (child_root / "tpe-publication.json").is_file()
                            with pytest.raises(ValueError):
                                load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id)
                        assert "tpe_publication_settlement" not in repository.get_run(child_id)
                        assert _files(child_root / "tpe-delivery-recovery") == recovery_files and _files(root) == files[0]
                    finally:
                        with repository._connect() as connection:
                            repository._upsert_run(connection, source_before)
                    return
                publication_owner = TPEPublicationStopRecorder(repository, child_request, order, bill)
                publication_runners = NodeRunnerRegistry()
                if recovered_publication:
                    runners = {"recovered_publish_failed": _publication_worker_failed,
                               "recovered_publish_canceled": _publication_worker_canceled,
                               "recovered_publish_crashed": _publication_worker_crashed,
                               "recovered_publish_commit": _publication_worker_commit_crashed}
                    publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", runners[recovered_publication]))
                    with pytest.raises(CancellationRequested if recovered_publication == "recovered_publish_canceled" else NodeExecutionError):
                        NodeProcessExecutor(timeout_seconds=40, require_parent_death_containment=True).execute(
                            publication_runners, child_request, before_process_start=publication_owner.arm,
                            on_process_stopped=publication_owner.record)
                    mode = ("interrupted" if recovered_publication == "recovered_publish_crashed" else
                            "uncommitted" if recovered_publication == "recovered_publish_commit" else
                            "canceled" if recovered_publication == "recovered_publish_canceled" else "failed")
                    current = repository.get_run(child_id)
                    assert current["tpe_publication"]["phase"] == (mode if mode in {"failed", "canceled"} else "publishing")
                    assert current["status"] == "running"
                    assert (child_root / "tpe-publication.json").exists() == (mode == "uncommitted")
                    if mode in {"interrupted", "uncommitted"}:
                        assert (child_root / "onnx/blackbox_step.onnx").is_file()
                    else:
                        assert not (child_root / "onnx/blackbox_step.onnx").exists()
                    snapshot = _files(child_root)
                    readonly = ReadOnlyRunRepository(repository.db_path)
                    with monkeypatch.context() as stopped_patch:
                        _forbid_writes(stopped_patch)
                        with pytest.raises(ValueError):
                            load_published_tpe_delivery(readonly, tmp_path, child_id)
                        with pytest.raises((ValueError, OSError)):
                            settle_publication_supervision(repository, child_request, order)
                        assert "tpe_publication_settlement" not in repository.get_run(child_id)
                        stopped = inspect_publication_stopped(readonly, child_request, order)
                        assert stopped["exitcode"] == (90 if mode == "interrupted" else 91 if mode == "uncommitted" else 0)
                        assert stopped["tree_exit_status"] == "observed_empty_owned_job" and not stopped["timed_out"]
                        assert stopped["charged_seconds"] == bill["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
                        assert stopped["reserved_epochs"] == bill["reserved_epochs"]
                        audited = inspect_publication_settlement(readonly, child_request, order, mode=mode)
                        assert audited["phase"] == ("commit_uncertain" if mode == "uncommitted" else mode)
                        if mode in {"failed", "canceled"}:
                            assert audited["error_type"] == ("CancellationRequested" if recovered_publication == "recovered_publish_canceled" else "OSError")
                        publication_bill, existed = settle_publication_supervision(repository, child_request, order, mode=mode)
                        assert not existed and publication_bill == {**audited, "settlement_performed": True}
                        assert settle_publication_supervision(repository, child_request, order, mode=mode) == (publication_bill, True)
                    assert _files(child_root) == snapshot
                    assert _files(child_root / "tpe-delivery-recovery") == recovery_files and _files(root) == files[0]
                    repository.upsert_run({**repository.get_run(child_id), "tpe_publication_settlement": {"phase": "unused"}})
                    assert repository.get_run(child_id)["tpe_publication_settlement"] == publication_bill
                    assert not publication_bill["run_success_authorized"]
                    from dsnnml.service.order_repository import OrderConflictError

                    with pytest.raises(OrderConflictError):
                        publish_tpe_delivery(repository, tmp_path, child_id)
                    with pytest.raises(ValueError):
                        publication_owner.arm()
                    with pytest.raises(ValueError):
                        publication_owner.record({})
                    return
                publication_runners.register(FunctionNodeRunner("CNNFieldEncoder", _publication_worker))
                delivered = NodeProcessExecutor(timeout_seconds=40, require_parent_death_containment=True).execute(
                    publication_runners, child_request, before_process_start=publication_owner.arm,
                    on_process_stopped=publication_owner.record)
                delivered.output_artifacts["predictions"].validate()
                publication_state = repository.get_run(child_id)["tpe_publication"]
                assert publication_state["phase"] == "published"
                assert publication_state["charged_seconds"] == bill["charged_seconds"] + publication_state["publication_elapsed_seconds"]
                assert publication_state["reserved_epochs"] == bill["reserved_epochs"]
                snapshot = _files(child_root)
                from dsnnml.service import tpe_publication
                from dsnnml.service.order_repository import AuthorityChangedError

                source_before = repository.get_run("run")
                original_result = tpe_publication._node_result
                original_inspector = tpe_publication.inspect_publication_settlement
                def changed_reload(context, *args):
                    result = original_result(context, *args)
                    if context.runtime.run_id == child_id:
                        repository.upsert_run({**source_before, "status": "canceled"})
                    return result
                def changed_settlement(repo, node_request, *args, **kwargs):
                    result = original_inspector(repo, node_request, *args, **kwargs)
                    if node_request.runtime.run_id == child_id:
                        repository.upsert_run({**source_before, "status": "canceled"})
                    return result
                for reload_race in (True, False):
                    try:
                        with monkeypatch.context() as race_patch:
                            _forbid_writes(race_patch)
                            if reload_race:
                                race_patch.setattr(tpe_publication, "_node_result", changed_reload)
                                with pytest.raises(ValueError, match="authority changed"):
                                    load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id)
                            else:
                                race_patch.setattr(tpe_publication, "inspect_publication_settlement", changed_settlement)
                                with pytest.raises(AuthorityChangedError):
                                    settle_publication_supervision(repository, child_request, order)
                            assert "tpe_publication_settlement" not in repository.get_run(child_id)
                    finally:
                        with repository._connect() as connection:
                            repository._upsert_run(connection, source_before)
                with monkeypatch.context() as publication_patch:
                    _forbid_writes(publication_patch)
                    loaded = load_published_tpe_delivery(ReadOnlyRunRepository(repository.db_path), tmp_path, child_id)
                    assert loaded.to_transport_dict() == replace(delivered).to_transport_dict()
                    publication_report = inspect_publication_settlement(ReadOnlyRunRepository(repository.db_path), child_request, order)
                    publication_bill, existed = settle_publication_supervision(repository, child_request, order)
                    assert not existed and publication_bill == {**publication_report, "settlement_performed": True}
                    assert settle_publication_supervision(repository, child_request, order) == (publication_bill, True)
                assert _files(child_root) == snapshot
                assert _files(child_root / "tpe-delivery-recovery") == recovery_files and _files(root) == files[0]
                assert repository.get_run(child_id)["status"] == "running"
                assert not publication_bill["run_success_authorized"]
                from dsnnml.service.order_repository import OrderConflictError

                with pytest.raises(OrderConflictError):
                    publish_tpe_delivery(repository, tmp_path, child_id)
                return
            with monkeypatch.context() as export_patch:
                export_patch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("recovery export trained"))
                if recovery_export_fault:
                    attempt = child_root / "tpe-delivery-recovery"
                    if recovery_export_fault in {"recovery_export_fail", "recovery_export_cancel"}:
                        def fail_recovery_export(*args, **kwargs):
                            if recovery_export_fault == "recovery_export_cancel":
                                raise CancellationRequested("cancel recovery ONNX export", "test_export")
                            raise OSError("owned recovery ONNX failure")
                        export_patch.setattr(torch.onnx, "export", fail_recovery_export)
                    elif recovery_export_fault == "recovery_export_existing":
                        existing = child_root / imported["target_trial"] / "cnn"
                        existing.mkdir()
                        (existing / "sentinel").write_bytes(b"preserve existing recovery artifact")
                    else:
                        original_upsert = repository._upsert_run
                        def fail_recovery_export_commit(connection, info):
                            original_upsert(connection, info)
                            if info["tpe_delivery_recovery"]["phase"] == "exported":
                                raise OSError("recovery export commit failed")
                        export_patch.setattr(repository, "_upsert_run", fail_recovery_export_commit)
                    expected_error = (CancellationRequested if recovery_export_fault == "recovery_export_cancel" else
                                      ValueError if recovery_export_fault == "recovery_export_existing" else OSError)
                    with pytest.raises(expected_error):
                        execute_delivery_recovery(repository, tmp_path, "run", child_id)
                    state = repository.get_run(child_id)["tpe_delivery_recovery"]
                    assert state["phase"] == ("failed" if recovery_export_fault == "recovery_export_fail" else
                                              "canceled" if recovery_export_fault == "recovery_export_cancel" else "executing")
                    if recovery_export_fault == "recovery_export_existing":
                        assert _files(existing) == {"sentinel": b"preserve existing recovery artifact"}
                        assert not (attempt / "execution-terminal.json").exists()
                    else:
                        terminal = json.loads((attempt / "execution-terminal.json").read_text())
                        assert terminal["phase"] == ("exported" if recovery_export_fault == "recovery_export_commit" else state["phase"])
                        assert terminal["charged_seconds"] == imported["charged_seconds"] + terminal["execution_elapsed_seconds"]
                        assert terminal["reserved_epochs"] == imported["reserved_epochs"]
                    assert _files(root) == files[0]
                    assert repository.get_run(child_id)["status"] == "running"
                    with pytest.raises(ValueError, match="unused prepared"):
                        execute_delivery_recovery(repository, tmp_path, "run", child_id)
                    return
                recovery_export = execute_delivery_recovery(repository, tmp_path, "run", child_id)
            assert recovery_export["export_performed"] and not recovery_export["publication_performed"]
            terminal = recovery_export["terminal"]
            assert terminal["phase"] == "exported" and terminal["reserved_epochs"] == imported["reserved_epochs"]
            assert terminal["charged_seconds"] == imported["charged_seconds"] + terminal["execution_elapsed_seconds"]
            assert not terminal["publication_authorized"]
            card = json.loads((child_root / "tpe-delivery-recovery/card.json").read_text())
            assert card["training"]["hpo"]["selected_trial"] == recovery["selection"]["selected_trial"]
            assert card["artifacts"]["report"] == str(child_root / "tpe-delivery-recovery/report.json")
            assert _files(root) == files[0]
            assert repository.get_run(child_id)["status"] == "running"
            assert repository.get_run(child_id)["tpe_delivery_recovery"]["phase"] == "exported"
            with pytest.raises(ValueError, match="unused prepared"):
                execute_delivery_recovery(repository, tmp_path, "run", child_id)
        return
    if fault == "existing_directory":
        (root / "tpe-delivery").mkdir()
        (root / "tpe-delivery/sentinel").write_bytes(b"preserve existing contents")
        existing = _files(root / "tpe-delivery")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("delivery trained"))
    if fault == "export":
        def broken_export(*args, **kwargs):
            raise OSError("injected ONNX export failure")
        monkeypatch.setattr(torch.onnx, "export", broken_export)
    if fault == "commit":
        original = repository._upsert_run
        def broken_commit(connection, info):
            original(connection, info)
            if info[FIELD]["phase"] == "exported":
                raise OSError("injected export commit failure")
        monkeypatch.setattr(repository, "_upsert_run", broken_commit)
    if fault:
        with pytest.raises(OSError):
            execute_reserved_tpe_delivery(repository, tmp_path, "run")
        assert repository.get_run("run")[FIELD]["phase"] == (
            "executing" if fault in {"commit", "existing_directory"} else "failed")
        if fault == "existing_directory":
            assert _files(root / "tpe-delivery") == existing
    else:
        exported = execute_reserved_tpe_delivery(repository, tmp_path, "run")
        assert exported["export_performed"] and not exported["publication_performed"]
        assert exported["terminal"]["phase"] == "exported"
        assert exported["terminal"]["reserved_epochs"] == 2
        assert exported["terminal"]["charged_seconds"] >= reserved["charged_seconds"]
        card = json.loads((root / exported["terminal"]["artifacts"]["base_card"]["path"]).read_text())
        assert card["training"]["hpo"]["selected_trial"] == 1
        assert not card["training"]["hpo"]["test_used_for_selection"]
        assert card["evaluation"]["onnx_parity"]["passed"]
        assert card["artifacts"]["report"] == exported["artifacts"]["report"]
    assert _files(root / "tpe") == source_files
    assert repository.get_run("run")["status"] == "running"
    with pytest.raises(ValueError, match="unused reserved"):
        execute_reserved_tpe_delivery(repository, tmp_path, "run")
