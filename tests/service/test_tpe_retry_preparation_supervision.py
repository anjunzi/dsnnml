"""Real owner stops and binding guards, not numerical preparation approval."""

import json
import os

import pytest

from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_retry_preparation_supervision import (
    TPERetryPreparationStopRecorder,
    inspect_retry_preparation_stopped,
)
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_preparation_supervision import setup
from tests.service.test_tpe_supervision import _crashed, _success, simulated_stop


def prepared(tmp_path, stage):
    repo, order, request, root = setup(tmp_path, "verification")
    if stage == "preparation":
        run = repo.get_run(root.name)
        reserved = {"version": "tpe-retry-reservation-v1", "phase": "reserved", "source_run_id": "run",
                    "child_run_id": root.name, "plan": {"synthetic": True}, "recovery_authorized": False,
                    "charged_seconds": 12., "remaining_seconds": 108., "reserved_epochs": 3}
        with repo._connect() as connection:
            repo._upsert_run(connection, {**run, FIELD: reserved})
    owner = TPERetryPreparationStopRecorder(repo, request, order, stage=stage)
    return repo, order, request, root, owner


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("crashed", [False, True])
def test_real_preparation_owner_stop_never_authorizes_or_changes_run(tmp_path, stage, crashed):
    repo, order, request, root, owner = prepared(tmp_path, stage)
    before = repo.get_run_with_order(root.name)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _crashed if crashed else _success))

    def execute():
        return NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=owner.arm, on_process_stopped=owner.record)

    if crashed:
        with pytest.raises(NodeExecutionError):
            execute()
    else:
        execute()
    snapshot = _files(root)
    report = inspect_retry_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert report["exitcode"] == (85 if crashed else 0) and not report["timed_out"]
    assert report["elapsed_seconds_upper_bound"] > 0
    assert not report["recovery_authorized"] and not report["settlement_performed"]
    assert report["stage"] == stage and report["source_run_id"] == "run"
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot
    assert not (root / "tpe").exists()
    with pytest.raises(ValueError):
        owner.arm()
    with pytest.raises(ValueError):
        owner.record(simulated_stop())


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("target", ["baseline", "start", "exit"])
@pytest.mark.parametrize("missing", [False, True])
def test_missing_or_changed_observation_cannot_be_read(tmp_path, stage, target, missing):
    repo, order, request, root, owner = prepared(tmp_path, stage)
    # Synthetic stop only exercises file/binding validation, never real ownership.
    owner.arm()
    owner.record(simulated_stop())
    path = root / ("tpe-retry-" + stage + "-" + target + ".json")
    if missing:
        path.rename(path.with_suffix(".withheld"))
    else:
        path.write_text("{}")
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises((ValueError, OSError)):
        inspect_retry_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["source", "child", "order", "partial_start", "attempt_directory"])
def test_owner_rejects_changed_authority_and_used_starts(tmp_path, stage, fault):
    repo, order, request, root, owner = prepared(tmp_path, stage)
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "order":
        changed = {**order, "unexpected": True}
        with repo._connect() as connection:
            connection.execute("UPDATE production_orders SET order_json=? WHERE order_id=?",
                               (json.dumps(changed), order["order_id"]))
    elif fault == "partial_start":
        (root / ("tpe-retry-" + stage + "-baseline.json")).write_text("{}")
    else:
        (root / "tpe").mkdir()
    snapshot = _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    assert not owner.armed and _files(root) == snapshot


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_bad_stop_or_unarmed_owner_cannot_create_observation(tmp_path, stage):
    repo, order, request, root, owner = prepared(tmp_path, stage)
    with pytest.raises(ValueError):
        owner.record(simulated_stop())
    owner.arm()
    snapshot = _files(root)
    with pytest.raises(ValueError):
        owner.record({"tree": {}, "timed_out": False, "elapsed_seconds": -1})
    assert not owner.recorded and _files(root) == snapshot


def _actual_preparation(context, stage):
    import torch

    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch
    from dsnnml.service.tpe_retry_reservation import reserve_tpe_retry

    def forbidden(*args, **kwargs):
        raise AssertionError("training preparation must not update weights or export")
    torch.optim.Adam.step = forbidden
    torch.optim.SGD.step = forbidden
    torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    repo = ProductionOrderRepository(root.parent)
    function = reserve_tpe_retry if stage == "verification" else prepare_tpe_retry_dispatch
    source_id = repo.get_run(root.name)["source_job_id"]
    result = function(repo, root.parent, source_id, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _actual_verification(context):
    return _actual_preparation(context, "verification")


def _actual_import(context):
    return _actual_preparation(context, "preparation")


def _preparation_failure_worker(context, stage, mode):
    from dsnnml.service import tpe_retry_preparation, tpe_retry_reservation

    if mode == "unclaimed":
        os._exit(91)

    def fail():
        if mode == "interrupted":
            os._exit(92)
        if mode == "canceled":
            from dsnnml.domain.cancellation import CancellationRequested

            raise CancellationRequested("owned preparation cancellation after claim")
        raise RuntimeError("owned preparation failure after claim")

    if stage == "verification":
        def failed_plan(*args, **kwargs):
            fail()
        tpe_retry_reservation.plan_tpe_retry = failed_plan
    else:
        original = tpe_retry_preparation.import_tpe_checkpoint

        def partial_import(*args, **kwargs):
            original(*args, **kwargs)
            fail()
        tpe_retry_preparation.import_tpe_checkpoint = partial_import
    return _actual_preparation(context, stage)


def _verification_unclaimed(context):
    return _preparation_failure_worker(context, "verification", "unclaimed")


def _verification_interrupted(context):
    return _preparation_failure_worker(context, "verification", "interrupted")


def _verification_failed(context):
    return _preparation_failure_worker(context, "verification", "failed")


def _preparation_unclaimed(context):
    return _preparation_failure_worker(context, "preparation", "unclaimed")


def _preparation_interrupted(context):
    return _preparation_failure_worker(context, "preparation", "interrupted")


def _preparation_failed(context):
    return _preparation_failure_worker(context, "preparation", "failed")


def _preclaim_worker(context, failure):
    from dsnnml.domain.cancellation import CancellationRequested
    from tests.service.test_tpe_supervision import _retry_worker

    class BeforeClaim:
        def raise_if_requested(self, point):
            if point == "tpe_before_execution_claim" and failure != "crash":
                if failure == "cancel":
                    raise CancellationRequested("owned preclaim cancellation", point)
                raise RuntimeError("owned preclaim failure")
            if point == "tpe_before_execution_commit" and failure == "crash":
                os._exit(88)  # Only this test-owned Worker, before any SQL claim.

    context.cancellation_token = BeforeClaim()
    return _retry_worker(context)


def _preclaim_failed(context):
    return _preclaim_worker(context, "failure")


def _preclaim_canceled(context):
    return _preclaim_worker(context, "cancel")


def _preclaim_crashed(context):
    return _preclaim_worker(context, "crash")


def _claimed_unstarted_crashed(context):
    import os

    from dsnnml.service import tpe_retry_execution
    from tests.service.test_tpe_supervision import _retry_worker

    def exit_before_source_proof(*args, **kwargs):
        os._exit(89)

    tpe_retry_execution.plan_tpe_retry = exit_before_source_proof
    return _retry_worker(context)


def _unstarted_failed(context):
    return _unstarted_terminal_worker(context, "failed")


def _unstarted_canceled(context):
    return _unstarted_terminal_worker(context, "canceled")


def _unstarted_uncommitted(context):
    return _unstarted_terminal_worker(context, "uncommitted")


def _unstarted_terminal_worker(context, mode):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_retry_execution
    from dsnnml.service.order_repository import ProductionOrderRepository
    from tests.service.test_tpe_supervision import _retry_worker

    def fail_before_source_proof(*args, **kwargs):
        if mode == "canceled":
            raise CancellationRequested("owned cancellation before start", "unstarted_test")
        raise RuntimeError("owned failure after claim before start")

    if mode == "uncommitted":
        original = ProductionOrderRepository._upsert_run

        def crash_before_commit(self, connection, info):
            original(self, connection, info)
            if info.get("tpe_recovery_reservation", {}).get("phase") == "failed":
                os._exit(90)

        ProductionOrderRepository._upsert_run = crash_before_commit
    tpe_retry_execution.plan_tpe_retry = fail_before_source_proof
    return _retry_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("seal_verification", [False, True, "failed", "canceled", "hard_exit", "uncommitted",
                                               "preclaim_failed", "preclaim_canceled", "preclaim_crashed", "claimed_unstarted",
                                               "unstarted_failed", "unstarted_canceled", "unstarted_uncommitted",
                                               "verification_unclaimed", "verification_interrupted", "verification_failed",
                                               "preparation_unclaimed", "preparation_interrupted", "preparation_failed"])
def test_real_partial_checkpoint_verification_and_import_have_independent_stops(tmp_path, seal_verification):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_supervision import TPEStopRecorder
    from tests.service.test_tpe_retry_registration import child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    repo, source_root = _setup(tmp_path)
    source = repo.get_run_with_order("run")
    order = source["order"]

    def request(run_id):
        context = prepare_tpe_order(order, tmp_path / run_id, run_id)["context"]
        return NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)

    source_request = request("run")
    owner = TPEStopRecorder(source_request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _partial_tpe_failure))
    with pytest.raises(NodeExecutionError, match="partial TPE failure"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, source_request, before_process_start=owner.arm, on_process_stopped=owner.record)
    closed = {**repo.get_run("run"), "status": "failed"}
    repo.upsert_run(closed)
    (source_root / "status.json").write_text(json.dumps(closed))
    source = repo.get_run_with_order("run")
    target = child(source, "observed-training-import")
    repo.reserve_retry(source=source, initial_run=target)
    repo.upsert_run({**target, "status": "running"})
    root = tmp_path / target["job_id"]
    root.mkdir()
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
    source_files = _files(source_root)
    target_request = request(root.name)
    reports = []
    for stage, worker in (("verification", _actual_verification), ("preparation", _actual_import)):
        recorder = TPERetryPreparationStopRecorder(repo, target_request, order, stage=stage)
        runners = NodeRunnerRegistry()
        fault_workers = {"verification_unclaimed": _verification_unclaimed,
                         "verification_interrupted": _verification_interrupted, "verification_failed": _verification_failed,
                         "preparation_unclaimed": _preparation_unclaimed,
                         "preparation_interrupted": _preparation_interrupted, "preparation_failed": _preparation_failed}
        if seal_verification in fault_workers and seal_verification.startswith(stage + "_"):
            from dsnnml.service.tpe_retry_plan import plan_tpe_retry
            from dsnnml.service.tpe_retry_preparation_supervision import (
                inspect_closed_retry_preparation_failure,
                inspect_retry_preparation_failure,
                settle_retry_preparation_failure,
            )

            runners.register(FunctionNodeRunner("CNNFieldEncoder", fault_workers[seal_verification]))
            with pytest.raises(NodeExecutionError):
                NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
                    runners, target_request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
            mode = seal_verification.split("_", 1)[1]
            saved, snapshot = repo.get_run(root.name), _files(root)
            report = inspect_retry_preparation_failure(repo, target_request, order, recorder.baseline, stage=stage, mode=mode)
            budget = (plan_tpe_retry(repo, tmp_path, "run", root.name)["authority"] if stage == "verification"
                      else saved["tpe_retry_preparation_success"]["verification"]["report"])
            assert report["charged_seconds"] == budget["charged_seconds"] + report["stage_seconds_upper_bound"]
            assert report["remaining_seconds"] == max(0., budget["remaining_seconds"] - report["stage_seconds_upper_bound"])
            assert report["reserved_epochs"] == (2 if stage == "verification" else 3)
            assert not any(report[key] for key in ("settlement_performed", "recovery_authorized", "import_authorized"))
            assert inspect_retry_preparation_failure(repo, target_request, order, recorder.baseline, stage=stage, mode=mode) == report
            assert repo.get_run(root.name) == saved and _files(root) == snapshot
            assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
            bill, replayed = settle_retry_preparation_failure(repo, target_request, order, recorder.baseline, stage=stage, mode=mode)
            assert not replayed and bill == {**report, "settlement_performed": True}
            assert settle_retry_preparation_failure(repo, target_request, order, recorder.baseline, stage=stage, mode=mode) == (bill, True)
            assert repo.get_run(root.name) == {**saved, "tpe_retry_preparation_settlement": bill}
            assert _files(root) == snapshot and _files(source_root) == source_files
            repo.upsert_run({**repo.get_run(root.name), "status": "failed", "finished_at": "2026-10-12T18:00:00+08:00",
                             "error": "owned real preparation failure"})
            (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
            closed_run, closed_files = repo.get_run(root.name), _files(root)
            assert inspect_closed_retry_preparation_failure(repo, target_request, order) == report
            assert repo.get_run(root.name) == closed_run and _files(root) == closed_files
            assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
            assert not list(root.rglob("*.onnx"))
            if stage == "preparation" and mode != "unclaimed":
                assert (root / "tpe/trial-001").is_dir()
                assert any((root / "tpe/trial-001").rglob("*.pt"))
            if mode == "failed":
                third = {key: value for key, value in child(repo.get_run_with_order(root.name), "after-preparation-failure").items()
                         if not key.startswith("tpe_") and key not in {"finished_at", "error"}}
                repo.reserve_retry(source=repo.get_run_with_order(root.name), initial_run=third)
                repo.upsert_run({**third, "status": "running"})
                third_root = tmp_path / third["job_id"]
                third_root.mkdir()
                (third_root / "order.json").write_text(json.dumps(order))
                (third_root / "status.json").write_text(json.dumps(repo.get_run(third_root.name)))
                third_plan = plan_tpe_retry(repo, tmp_path, root.name, third_root.name)
                assert third_plan["authority"]["source_run_id"] == root.name
                assert third_plan["authority"]["checkpoint_source_run_id"] == "run"
                assert third_plan["authority"]["charged_seconds"] == bill["charged_seconds"]
                assert third_plan["authority"]["reserved_epochs"] == bill["reserved_epochs"]
                assert third_plan["planned_reserved_epochs"] == bill["reserved_epochs"] + 1
                if stage == "preparation":
                    from dsnnml.service.tpe_retry_preparation_supervision import (
                        seal_retry_import_success,
                        seal_retry_verification_success,
                    )

                    third_request = request(third_root.name)
                    for next_stage, next_worker, seal in (
                        ("verification", _actual_verification, seal_retry_verification_success),
                        ("preparation", _actual_import, seal_retry_import_success),
                    ):
                        next_owner = TPERetryPreparationStopRecorder(repo, third_request, order, stage=next_stage)
                        next_registry = NodeRunnerRegistry()
                        next_registry.register(FunctionNodeRunner("CNNFieldEncoder", next_worker))
                        NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
                            next_registry, third_request, before_process_start=next_owner.arm, on_process_stopped=next_owner.record)
                        entry, reused = seal(repo, third_request, order, next_owner.baseline)
                        assert not reused and entry["report"]["charged_seconds"] > bill["charged_seconds"]
                    ready = repo.get_run(third_root.name)[FIELD]
                    assert ready["phase"] == "prepared" and ready["reserved_epochs"] == 4
                    assert ready["imports"][0]["progress"]["completed_epoch"] == 1
                    from dsnnml.service.tpe_retry_supervision import (
                        TPERetryStopRecorder,
                        settle_retry_supervision,
                    )
                    from tests.service.test_tpe_supervision import _retry_worker

                    execution_owner = TPERetryStopRecorder(repo, third_request, order, ready)
                    execution_registry = NodeRunnerRegistry()
                    execution_registry.register(FunctionNodeRunner("CNNFieldEncoder", _retry_worker))
                    terminal = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
                        execution_registry, third_request, before_process_start=execution_owner.arm,
                        on_process_stopped=execution_owner.record)
                    assert terminal.outputs["phase"] == "trials_completed"
                    execution_bill, reused = settle_retry_supervision(repo, third_request, order, execution_owner.prepared)
                    assert not reused and execution_bill["reserved_epochs"] == 4
                    assert execution_bill["charged_seconds"] > entry["report"]["charged_seconds"]
                    assert settle_retry_supervision(repo, third_request, order, execution_owner.prepared) == (execution_bill, True)
                    assert repo.get_run(third_root.name)["status"] == "running"
                    assert not list(third_root.rglob("*.onnx"))
                assert repo.get_run(root.name) == closed_run and _files(root) == closed_files
                assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
            return
        runners.register(FunctionNodeRunner("CNNFieldEncoder", worker))
        result = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
            runners, target_request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
        report = inspect_retry_preparation_stopped(target_request, order, recorder.baseline, stage=stage)
        assert report["exitcode"] == 0 and not report["timed_out"]
        assert report["elapsed_seconds_upper_bound"] >= result.outputs[stage + "_elapsed_seconds"]
        assert not report["recovery_authorized"] and not report["settlement_performed"]
        assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
        if stage == "verification":
            from dsnnml.service.tpe_retry_preparation_supervision import (
                inspect_retry_verification_cost,
            )

            snapshot = _files(root)
            saved = repo.get_run(root.name)
            cost = inspect_retry_verification_cost(repo, target_request, order, recorder.baseline)
            assert cost["charged_seconds"] == (result.outputs["plan"]["authority"]["charged_seconds"]
                                                + report["elapsed_seconds_upper_bound"])
            assert cost["reserved_epochs"] == 3 and not cost["recovery_authorized"]
            assert not cost["settlement_performed"]
            assert repo.get_run(root.name) == saved and _files(root) == snapshot
            if seal_verification:
                from dsnnml.service.tpe_retry_preparation_supervision import (
                    seal_retry_verification_success,
                )

                entry, reused = seal_retry_verification_success(repo, target_request, order, recorder.baseline)
                assert not reused and entry["report"] == {**cost, "settlement_performed": True}
                assert not entry["dispatch_authorized"]
                assert seal_retry_verification_success(repo, target_request, order, recorder.baseline) == (entry, True)
                assert repo.get_run(root.name)[FIELD] == saved[FIELD]
                assert _files(root) == snapshot and _files(source_root) == source_files
            else:
                from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch

                with pytest.raises(ValueError, match="protected success ledger"):
                    TPERetryPreparationStopRecorder(repo, target_request, order, stage="preparation")
                with pytest.raises(ValueError, match="protected success ledger"):
                    prepare_tpe_retry_dispatch(repo, tmp_path, "run", root.name)
                assert repo.get_run(root.name) == saved and _files(root) == snapshot
                return
        reports.append(report)
    assert reports[0]["baseline_sha256"] != reports[1]["baseline_sha256"]
    current = repo.get_run(root.name)
    assert current[FIELD]["phase"] == "prepared" and current["status"] == "running"
    assert current[FIELD]["imports"][0]["progress"]["completed_epoch"] == 1
    assert current[FIELD]["reserved_epochs"] == 3
    assert current[FIELD]["charged_seconds"] == entry["report"]["charged_seconds"] + current[FIELD]["preparation_elapsed_seconds"]
    assert current[FIELD]["remaining_seconds"] == entry["report"]["remaining_seconds"] - current[FIELD]["preparation_elapsed_seconds"]
    assert current["tpe_retry_preparation_success"]["verification"] == entry
    assert not list(root.rglob("*.onnx"))
    from dsnnml.service.tpe_retry_preparation_supervision import inspect_retry_import_cost

    snapshot = _files(root)
    cost = inspect_retry_import_cost(repo, target_request, order, recorder.baseline)
    assert cost["charged_seconds"] == entry["report"]["charged_seconds"] + reports[1]["elapsed_seconds_upper_bound"]
    assert cost["remaining_seconds"] == max(0., entry["report"]["remaining_seconds"] - reports[1]["elapsed_seconds_upper_bound"])
    assert cost["reserved_epochs"] == 3 and not cost["recovery_authorized"] and not cost["settlement_performed"]
    assert repo.get_run(root.name) == current and _files(root) == snapshot
    assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
    from dsnnml.service.tpe_retry_preparation_supervision import seal_retry_import_success

    sealed, reused = seal_retry_import_success(repo, target_request, order, recorder.baseline)
    assert not reused and sealed["report"] == {**cost, "settlement_performed": True}
    assert sealed["result"] == current[FIELD] and not sealed["dispatch_authorized"]
    assert seal_retry_import_success(repo, target_request, order, recorder.baseline) == (sealed, True)
    assert repo.get_run(root.name) == {**current, "tpe_retry_preparation_success": {
        "verification": entry, "preparation": sealed}}
    assert _files(root) == snapshot and _files(source_root) == source_files
    from dsnnml.service.tpe_retry_preparation_supervision import load_retry_execution_prepared
    from dsnnml.service.tpe_retry_supervision import (
        TPERetryStopRecorder,
        load_retry_prepared,
        settle_retry_supervision,
    )
    from tests.service.test_tpe_supervision import (
        _retry_worker,
        _retry_worker_canceled,
        _retry_worker_commit_crashed,
        _retry_worker_crashed,
        _retry_worker_failed,
    )

    ready = load_retry_execution_prepared(repo, target_request, order)
    assert ready["charged_seconds"] == sealed["report"]["charged_seconds"]
    assert ready["remaining_seconds"] == sealed["report"]["remaining_seconds"]
    original = repo.get_run(root.name)[FIELD]
    retry_owner = TPERetryStopRecorder(repo, target_request, order, original)
    assert retry_owner.prepared == ready
    runners = NodeRunnerRegistry()
    worker = {"failed": _retry_worker_failed, "canceled": _retry_worker_canceled,
              "hard_exit": _retry_worker_crashed, "uncommitted": _retry_worker_commit_crashed,
              "preclaim_failed": _preclaim_failed, "preclaim_canceled": _preclaim_canceled,
              "preclaim_crashed": _preclaim_crashed,
              "claimed_unstarted": _claimed_unstarted_crashed,
              "unstarted_failed": _unstarted_failed, "unstarted_canceled": _unstarted_canceled,
              "unstarted_uncommitted": _unstarted_uncommitted}.get(seal_verification, _retry_worker)
    runners.register(FunctionNodeRunner("CNNFieldEncoder", worker))
    executor = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True)
    if seal_verification is True:
        continued = executor.execute(runners, target_request, before_process_start=retry_owner.arm,
                                     on_process_stopped=retry_owner.record)
        terminal = continued.outputs
        assert terminal["phase"] == "trials_completed" and terminal["reserved_epochs"] == 3
        assert terminal["charged_seconds"] == ready["charged_seconds"] + terminal["execution_elapsed_seconds"]
    else:
        from dsnnml.domain.cancellation import CancellationRequested

        with pytest.raises(CancellationRequested if seal_verification in {"canceled", "preclaim_canceled", "unstarted_canceled"} else NodeExecutionError):
            executor.execute(runners, target_request, before_process_start=retry_owner.arm,
                             on_process_stopped=retry_owner.record)
    assert load_retry_prepared(repo, target_request, order) == ready
    preclaim = isinstance(seal_verification, str) and seal_verification.startswith("preclaim_")
    mode = {"interrupted": seal_verification in {"hard_exit", "claimed_unstarted"},
            "uncommitted": seal_verification in {"uncommitted", "unstarted_uncommitted"},
            "preclaim": preclaim}
    bill, reused = settle_retry_supervision(repo, target_request, order, ready, **mode)
    assert not reused and bill["charged_seconds"] > ready["charged_seconds"]
    assert bill["charged_seconds"] == ready["charged_seconds"] + bill["execution_seconds_upper_bound"]
    expected_phase = {True: "trials_completed", "failed": "failed", "canceled": "canceled",
                      "hard_exit": "interrupted", "uncommitted": "commit_uncertain",
                      "preclaim_failed": "preclaim_stopped", "preclaim_canceled": "preclaim_stopped",
                      "preclaim_crashed": "preclaim_stopped", "claimed_unstarted": "claimed_unstarted",
                      "unstarted_failed": "failed", "unstarted_canceled": "canceled",
                      "unstarted_uncommitted": "commit_uncertain"}[seal_verification]
    assert bill["phase"] == expected_phase and bill["reserved_epochs"] == 3
    assert settle_retry_supervision(repo, target_request, order, ready, **mode) == (bill, True)
    assert repo.get_run(root.name)["tpe_retry_preparation_success"]["preparation"] == sealed
    assert repo.get_run(root.name)["status"] == "running" and not list(root.rglob("*.onnx"))
    assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
    if seal_verification is True:
        # A completed terminal must never replace a missing start proof.
        start = root / "tpe/retry-start.json"
        raw_start = start.read_bytes()
        before_missing, files_before_missing = repo.get_run(root.name), _files(root)
        start.unlink()
        try:
            with pytest.raises(ValueError):
                settle_retry_supervision(repo, target_request, order, ready)
            assert repo.get_run(root.name) == before_missing
        finally:
            start.write_bytes(raw_start)
        assert _files(root) == files_before_missing
    if preclaim:
        from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry

        assert repo.get_run(root.name)[FIELD] == original and not bill["training_claimed"]
        assert not (root / "tpe/retry-start.json").exists() and not (root / "tpe/retry-terminal.json").exists()
        with pytest.raises(ValueError):
            execute_prepared_tpe_retry(repo, tmp_path, "run", root.name)
    if seal_verification == "claimed_unstarted":
        assert repo.get_run(root.name)[FIELD] == {**ready, "phase": "executing"}
        assert bill["training_claimed"] and bill["exitcode"] == 89
        assert not (root / "tpe/retry-start.json").exists() and not (root / "tpe/retry-terminal.json").exists()
    if seal_verification in {"unstarted_failed", "unstarted_canceled", "unstarted_uncommitted"}:
        assert not (root / "tpe/retry-start.json").exists() and (root / "tpe/retry-terminal.json").is_file()
        assert repo.get_run(root.name)[FIELD]["phase"] == {"unstarted_failed": "failed", "unstarted_canceled": "canceled",
                                                        "unstarted_uncommitted": "executing"}[seal_verification]
        if seal_verification == "unstarted_uncommitted":
            with pytest.raises(ValueError):
                settle_retry_supervision(repo, target_request, order, ready)
    from dsnnml.service.tpe_retry_preparation_supervision import inspect_retry_preparation_history

    before, snapshot = repo.get_run(root.name), _files(root)
    history = inspect_retry_preparation_history(repo, target_request, order)
    assert {**history["preparation"], "settlement_performed": True} == sealed["report"]
    assert not history["current_model_verified"] and not history["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == snapshot
    prefix = root / "tpe/journal" / f"{ready['inherited_journal']['revision']:04d}.json"
    raw = prefix.read_bytes()
    prefix.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        inspect_retry_preparation_history(repo, target_request, order)
    prefix.write_bytes(raw)
    assert repo.get_run(root.name) == before and _files(root) == snapshot
    if seal_verification in {"failed", "hard_exit", "preclaim_failed", "preclaim_crashed", "claimed_unstarted", "unstarted_failed",
                            "unstarted_uncommitted"}:
        from dsnnml.service.tpe_retry_supervision import inspect_closed_retry_source

        closed = {**before, "status": "failed", "finished_at": "2026-10-12T12:00:00+08:00",
                  "error": "owned minimal CPU retry failure"}
        repo.upsert_run(closed)
        (root / "status.json").write_text(json.dumps(closed))
        closed_files = _files(root)
        assert inspect_retry_preparation_history(repo, target_request, order) == history
        source_proof = inspect_closed_retry_source(repo, root, root.name, ready["plan"]["authority"]["identity"])
        assert source_proof["charged_seconds"] == bill["charged_seconds"] and source_proof["reserved_epochs"] == 3
        assert source_proof["source_kind"] == "supervised_retry"
        assert repo.get_run(root.name) == closed and _files(root) == closed_files
        if seal_verification == "failed":
            from dsnnml.service.tpe_retry_plan import plan_tpe_retry

            parent = repo.get_run_with_order(root.name)
            next_run = {key: value for key, value in child(parent, "third-generation").items()
                        if not key.startswith("tpe_") and key not in {"finished_at", "error"}}
            repo.reserve_retry(source=parent, initial_run=next_run)
            repo.upsert_run({**next_run, "status": "running"})
            next_root = tmp_path / next_run["job_id"]
            next_root.mkdir()
            (next_root / "order.json").write_text(json.dumps(order))
            (next_root / "status.json").write_text(json.dumps(repo.get_run(next_root.name)))
            plan = plan_tpe_retry(repo, tmp_path, root.name, next_root.name)
            assert plan["authority"]["charged_seconds"] == bill["charged_seconds"]
            assert plan["prior_reserved_epochs"] == 3 and plan["planned_reserved_epochs"] == 4
            assert plan["candidates"][0]["progress"]["completed_epoch"] == 1
            assert not plan["recovery_authorized"] and not plan["reservation_performed"]
            assert repo.get_run(root.name) == closed and _files(root) == closed_files
            next_request = request(next_root.name)
            for stage, worker in (("verification", _actual_verification), ("preparation", _actual_import)):
                next_owner = TPERetryPreparationStopRecorder(repo, next_request, order, stage=stage)
                workers = NodeRunnerRegistry()
                workers.register(FunctionNodeRunner("CNNFieldEncoder", worker))
                NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
                    workers, next_request, before_process_start=next_owner.arm, on_process_stopped=next_owner.record)
                seal = seal_retry_verification_success if stage == "verification" else seal_retry_import_success
                _, reused = seal(repo, next_request, order, next_owner.baseline)
                assert not reused
            third_ready = load_retry_execution_prepared(repo, next_request, order)
            assert third_ready["reserved_epochs"] == 4 and third_ready["charged_seconds"] > bill["charged_seconds"]
            third_stop = TPERetryStopRecorder(repo, next_request, order, repo.get_run(next_root.name)[FIELD])
            workers = NodeRunnerRegistry()
            workers.register(FunctionNodeRunner("CNNFieldEncoder", _retry_worker))
            third = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True).execute(
                workers, next_request, before_process_start=third_stop.arm, on_process_stopped=third_stop.record)
            assert third.outputs["phase"] == "trials_completed" and third.outputs["reserved_epochs"] == 4
            third_bill, reused = settle_retry_supervision(repo, next_request, order, third_ready)
            assert not reused
            assert third_bill["charged_seconds"] == third_ready["charged_seconds"] + third_bill["execution_seconds_upper_bound"]
            assert settle_retry_supervision(repo, next_request, order, third_ready) == (third_bill, True)
            assert repo.get_run(root.name) == closed and _files(root) == closed_files
            assert repo.get_run(next_root.name)["status"] == "running" and not list(next_root.rglob("*.onnx"))
        assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
