"""Owned Windows exits, including one minimal partial CPU TPE candidate."""

import json
import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import (
    TPEStopRecorder,
    inspect_stopped_tpe_retry,
    inspect_tpe_stopped,
)
from tests.service.test_cnn_api import _dataset, _request


def prepared(tmp_path, *, max_reserved_epochs=256, candidates=1, timeout_seconds=120):
    path = tmp_path / "data.npz"
    _dataset(path)
    order = {**_request(path), "order_id": "owned-tpe", "delivery_options": {}}
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {
        "sampler": "tpe", "search_space": {"lr": [.001] if candidates == 1 else [.001, .002]}, "max_trials": candidates,
        "timeout_seconds": timeout_seconds, "seed": 7, "startup_trials": candidates, "max_suggestions": 8,
        "max_reserved_epochs": max_reserved_epochs}
    workspace = tmp_path / "run"
    workspace.mkdir()
    context = prepare_tpe_order(order, workspace, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    return order, request, workspace


def _success(context):
    return NodeExecutionResult(metrics={"owned_probe": 1.})


def _failed(context):
    raise ValueError("owned stopped probe")


def _crashed(context):
    os._exit(85)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job observation")
@pytest.mark.parametrize("outcome", ["success", "failed", "crashed"])
def test_real_owned_worker_exit_is_bound_to_original_request(tmp_path, outcome):
    order, request, root = prepared(tmp_path)
    recorder = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder",
        {"success": _success, "failed": _failed, "crashed": _crashed}[outcome]))
    def run():
        return NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
    if outcome == "success":
        assert run().metrics["owned_probe"] == 1.
    else:
        with pytest.raises(NodeExecutionError):
            run()
    evidence = inspect_tpe_stopped(request, order)
    assert evidence["tree_exit_status"] == "observed_empty_owned_job"
    assert evidence["exitcode"] == (85 if outcome == "crashed" else 0)
    assert evidence["elapsed_seconds_upper_bound"] > 0 and evidence["recovery_authorized"] is False
    assert not (root / "tpe").exists()
    before = (root / "tpe-supervised-exit.json").read_bytes()
    with pytest.raises(ValueError):
        recorder.record(json.loads(before)["stopped"])
    with pytest.raises((ValueError, FileExistsError)):
        TPEStopRecorder(request, order).arm()
    assert (root / "tpe-supervised-exit.json").read_bytes() == before


def simulated_stop():
    return {"tree": {"backend": "windows_job_object", "active_processes": 0, "total_processes": 1,
                     "child_pid": 123, "supervisor_pid": 456, "exitcode": 0},
            "timed_out": False, "elapsed_seconds": .1}


@pytest.mark.parametrize("fault", ["active", "pid", "elapsed", "timeout_type", "unarmed"])
def test_bad_local_callback_data_never_creates_exit_evidence(tmp_path, fault):
    order, request, root = prepared(tmp_path)
    recorder = TPEStopRecorder(request, order)
    value = simulated_stop()
    if fault != "unarmed":
        recorder.arm()
    if fault == "active":
        value["tree"]["active_processes"] = 1
    elif fault == "pid":
        value["tree"]["supervisor_pid"] = value["tree"]["child_pid"]
    elif fault == "elapsed":
        value["elapsed_seconds"] = float("nan")
    elif fault == "timeout_type":
        value["timed_out"] = 1
    with pytest.raises(ValueError):
        recorder.record(value)
    assert not (root / "tpe-supervised-exit.json").exists()


def test_incomplete_intent_cannot_be_reopened_or_inferred_stopped(tmp_path):
    order, request, root = prepared(tmp_path)
    TPEStopRecorder(request, order).arm()
    with pytest.raises(FileExistsError):
        TPEStopRecorder(request, order).arm()
    with pytest.raises((ValueError, OSError)):
        inspect_tpe_stopped(request, order)
    assert not (root / "tpe-supervised-exit.json").exists()


def test_changed_request_or_intent_rejected(tmp_path):
    order, request, root = prepared(tmp_path)
    recorder = TPEStopRecorder(request, order)
    recorder.arm()
    (root / "tpe-supervision-start.json").write_text("{}")
    with pytest.raises(ValueError, match="intent"):
        recorder.record(simulated_stop())
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["seed"] += 1
    with pytest.raises(ValueError, match="order"):
        TPEStopRecorder(request, order)


def _partial_tpe_failure(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials

    order = json.loads((context.runtime.local_workspace() / "order.json").read_text(encoding="utf-8"))
    plan = prepare_tpe_order(order, context.runtime.local_workspace(), context.runtime.run_id)
    assert plan["context"].envelope.to_dict() == context.envelope.to_dict()
    class FailAfterEpoch:
        batches = 0
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    raise RuntimeError("owned partial TPE failure after one epoch")
    plan["context"].cancellation_token = FailAfterEpoch()
    execute_tpe_cnn_trials(plan["context"], plan["spec"], timeout_seconds=plan["timeout_seconds"],
                           max_reserved_epochs=plan["max_reserved_epochs"])
    raise AssertionError("partial failure did not occur")


def _completed_tpe_failure(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials

    order = json.loads((context.runtime.local_workspace() / "order.json").read_text(encoding="utf-8"))
    plan = prepare_tpe_order(order, context.runtime.local_workspace(), context.runtime.run_id)
    class FailAfterCompletion:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "tpe_before_trials_finish":
                raise RuntimeError("owned partial TPE failure after completed observation")
    plan["context"].cancellation_token = FailAfterCompletion()
    execute_tpe_cnn_trials(plan["context"], plan["spec"], timeout_seconds=plan["timeout_seconds"],
                           max_reserved_epochs=plan["max_reserved_epochs"])
    raise AssertionError("completed observation failure did not occur")


def _retry_worker(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry

    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)  # Existing temporary test database.
    source_id = repository.get_run(root.name)["source_job_id"]
    result = execute_prepared_tpe_retry(repository, root.parent, source_id, root.name,
                                        cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _retry_worker_crashed(context):
    class ExitDuringTraining:
        count = 0
        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.count += 1
                if self.count == 2:
                    os._exit(86)
    context.cancellation_token = ExitDuringTraining()
    return _retry_worker(context)


def _retry_worker_failed(context):
    class FailDuringTraining:
        count = 0
        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.count += 1
                if self.count == 2:
                    raise RuntimeError("owned cooperative worker failure")
    context.cancellation_token = FailDuringTraining()
    return _retry_worker(context)


def _retry_worker_canceled(context):
    from dsnnml.domain.cancellation import CancellationRequested

    class CancelDuringTraining:
        count = 0
        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.count += 1
                if self.count == 2:
                    raise CancellationRequested("owned worker cancellation", point)
    context.cancellation_token = CancelDuringTraining()
    return _retry_worker(context)


def _retry_worker_commit_crashed(context):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry

    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    original = repository._upsert_run
    def crash_before_commit(connection, info):
        original(connection, info)
        if info.get("tpe_recovery_reservation", {}).get("phase") == "trials_completed":
            os._exit(87)  # Own test process: SQLite transaction must roll back.
    repository._upsert_run = crash_before_commit
    execute_prepared_tpe_retry(repository, root.parent, "run", root.name,
                               cancellation_token=context.cancellation_token)
    raise AssertionError("commit-window crash did not occur")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job observation")
@pytest.mark.parametrize("plan_fault", [None, "completed", "epoch_budget", "missing_checkpoint", "corrupt_checkpoint",
                                       "next_candidate", "next_budget", "execution_cancel",
                                       "completion_before_publish", "completion_after_publish",
                                       "terminal_publication", "terminal_settlement",
                                       "supervised_retry", "supervised_crash", "supervised_commit_crash",
                                       "supervised_crash_third_worker", "supervised_failed", "supervised_canceled"])
def test_real_partial_tpe_source_combines_authority_and_stopped_time(tmp_path, plan_fault):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.order_repository import (
        ProductionOrderRepository,
        ReadOnlyRunRepository,
        _fingerprint,
    )
    from dsnnml.service.tpe_order_contract import CONTRACT

    third_worker = plan_fault == "supervised_crash_third_worker"
    terminal_error = {"supervised_failed": "failed", "supervised_canceled": "canceled"}.get(plan_fault)
    if third_worker:
        plan_fault = "supervised_crash"
    if terminal_error:
        plan_fault = "supervised_retry"
    order, request, root = prepared(tmp_path,
        max_reserved_epochs=2 if plan_fault == "epoch_budget" else 4 if plan_fault == "next_budget" else 256,
        candidates=2 if plan_fault in {"next_candidate", "next_budget"} else 1)
    repository = ProductionOrderRepository(tmp_path)
    source = {"job_id": "run", "order_id": order["order_id"], "status": "pending", "device": "cpu",
              "root_job_id": "run", "source_job_id": "", "attempt": 1,
              "delivery_options": {}, "internal_execution_contract": CONTRACT}
    repository.reserve(order=order, job_id="run", request_fingerprint="test-supervised-partial",
                       idempotency_key=None, initial_run=source)
    source["status"] = "running"
    repository.upsert_run(source)
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(source))
    recorder = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder",
                      _completed_tpe_failure if plan_fault == "completed" else _partial_tpe_failure))
    with pytest.raises(NodeExecutionError, match="partial TPE failure"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=recorder.arm, on_process_stopped=recorder.record)
    source["status"] = "failed"
    repository.upsert_run(source)
    (root / "status.json").write_text(json.dumps(source))
    child = {**source, "job_id": "retry", "source_job_id": "run", "attempt": 2, "status": "pending",
             "retry_reason": "continue", "retry_idempotency_key": "",
             "retry_request_fingerprint": _fingerprint({"source_job_id": "run", "reason": "continue"})}
    repository.reserve_retry(source=repository.get_run_with_order("run"), initial_run=child)
    child["status"] = "running"
    repository.upsert_run(child)
    (tmp_path / "retry").mkdir()
    (tmp_path / "retry/order.json").write_text(json.dumps(order))
    (tmp_path / "retry/status.json").write_text(json.dumps(child))
    result = inspect_stopped_tpe_retry(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", "retry")
    assert result["recovery_authorized"] is False
    assert result["tree_exit_status"] == "observed_empty_owned_job"
    assert result["charged_seconds"] >= result["journal_observed_seconds"] > 0
    assert result["reserved_epochs"] == 2
    assert result["supervisor_timed_out"] is False and result["supervisor_exitcode"] == 0
    pointers = list((root / "tpe").rglob("*-resume.json"))
    expected_epoch = 2 if plan_fault == "completed" else 1
    assert len(pointers) == 1 and json.loads(pointers[0].read_text())["completed_epoch"] == expected_epoch
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
    from dsnnml.service.tpe_retry_reservation import reserve_tpe_retry
    from tests.service.test_cnn_progress_inspection import _files, _forbid_writes

    if plan_fault in {"missing_checkpoint", "corrupt_checkpoint"}:
        checkpoint = next((root / "tpe").rglob("*.pt"))
        if plan_fault == "missing_checkpoint":
            checkpoint.unlink()  # Only this test's newly generated checkpoint.
        else:
            checkpoint.write_bytes(b"corrupt")
    before = _files(tmp_path)
    with pytest.MonkeyPatch.context() as patches:
        _forbid_writes(patches)
        if plan_fault in {"epoch_budget", "missing_checkpoint", "corrupt_checkpoint"}:
            with pytest.raises((ValueError, TimeoutError)):
                plan_tpe_retry(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", "retry")
            assert _files(tmp_path) == before
            with pytest.raises((ValueError, TimeoutError)):
                reserve_tpe_retry(repository, tmp_path, "run", "retry")
            failed = repository.get_run("retry")["tpe_recovery_reservation"]
            assert failed["phase"] == "verification_failed"
            assert failed["verification_elapsed_seconds"] > 0
            return
        plan = plan_tpe_retry(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", "retry")
    assert plan["recovery_authorized"] is False and plan["reservation_performed"] is False
    assert plan["prior_reserved_epochs"] == 2
    assert plan["replay_reserved_epochs"] == 2 - expected_epoch
    assert plan["planned_reserved_epochs"] == 4 - expected_epoch
    assert plan["candidates"][0]["progress"]["completed_epoch"] == expected_epoch
    assert 0 < plan["remaining_seconds_after_verification"] < result["remaining_seconds"]
    assert _files(tmp_path) == before
    with pytest.MonkeyPatch.context() as patches:
        _forbid_writes(patches)
        reserved = reserve_tpe_retry(repository, tmp_path, "run", "retry")
    assert reserved["phase"] == "reserved" and reserved["recovery_authorized"] is False
    assert reserved["reserved_epochs"] == 4 - expected_epoch
    assert reserved["charged_seconds"] > result["charged_seconds"]
    repository.upsert_run(child)  # A stale status write cannot erase its reservation.
    assert repository.get_run("retry")["tpe_recovery_reservation"] == reserved
    with pytest.raises(ValueError, match="already consumed"):
        reserve_tpe_retry(repository, tmp_path, "run", "retry")
    from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch

    source_before = _files(root)
    with pytest.MonkeyPatch.context() as patches:
        _forbid_writes(patches)
        ready = prepare_tpe_retry_dispatch(repository, tmp_path, "run", "retry")
    assert ready["phase"] == "prepared" and ready["recovery_authorized"] is False
    assert ready["charged_seconds"] > reserved["charged_seconds"]
    assert ready["imports"][0]["progress"]["completed_epoch"] == expected_epoch
    from dsnnml.service.tpe_journal import TPEProposalJournal

    inherited = TPEProposalJournal(tmp_path / "retry/tpe/journal", result["identity"])
    original = TPEProposalJournal(root / "tpe/journal", result["identity"])
    assert inherited.read() == original.read()
    assert ready["inherited_journal"]["sha256"] == result["journal_sha256"]
    next_event = inherited.propose(inherited.read()["state"]["revision"])
    assert next_event["status"] == ("complete" if expected_epoch == 2 else "resume_pending")
    assert _files(root) == source_before
    assert not list((tmp_path / "retry").rglob("*.onnx"))
    with pytest.raises(ValueError, match="unused reserved"):
        prepare_tpe_retry_dispatch(repository, tmp_path, "run", "retry")
    if plan_fault in {"supervised_retry", "supervised_crash", "supervised_commit_crash"}:
        from dsnnml.service.tpe_retry_supervision import (
            TPERetryStopRecorder,
            inspect_retry_settlement,
            inspect_retry_stopped,
            settle_retry_supervision,
        )

        prepared_child = prepare_tpe_order(order, tmp_path / "retry", "retry")["context"]
        child_request = NodeExecutionRequest(f"retry:{prepared_child.stage_id}:{prepared_child.node_id}",
                                            prepared_child.envelope, prepared_child.runtime)
        stop = TPERetryStopRecorder(repository, child_request, order, ready)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("CNNFieldEncoder", {
            "supervised_retry": (_retry_worker_failed if terminal_error == "failed" else
                                 _retry_worker_canceled if terminal_error == "canceled" else _retry_worker),
            "supervised_crash": _retry_worker_crashed,
            "supervised_commit_crash": _retry_worker_commit_crashed}[plan_fault]))
        executor = NodeProcessExecutor(timeout_seconds=45, require_parent_death_containment=True)
        if terminal_error or plan_fault in {"supervised_crash", "supervised_commit_crash"}:
            with pytest.raises(CancellationRequested if terminal_error == "canceled" else NodeExecutionError):
                executor.execute(registry, child_request, before_process_start=stop.arm, on_process_stopped=stop.record)
        else:
            output = executor.execute(registry, child_request, before_process_start=stop.arm, on_process_stopped=stop.record)
            assert output.outputs["phase"] == "trials_completed"
        stopped = inspect_retry_stopped(child_request, order, ready)
        from dsnnml.service.tpe_retry_supervision import load_retry_prepared

        # A new repository reader reloads the original budget without the old owner object.
        reloaded = load_retry_prepared(ReadOnlyRunRepository(repository.db_path), child_request, order)
        assert reloaded == ready
        assert inspect_retry_stopped(child_request, order, reloaded) == stopped
        saved_prepared_path = tmp_path / "retry/tpe-retry-prepared.json"
        saved_prepared_bytes = saved_prepared_path.read_bytes()
        saved_prepared_path.write_text(json.dumps({**ready, "charged_seconds": 0.}))
        with pytest.raises(ValueError):
            load_retry_prepared(ReadOnlyRunRepository(repository.db_path), child_request, order)
        saved_prepared_path.write_bytes(saved_prepared_bytes)
        assert stopped["tree_exit_status"] == "observed_empty_owned_job"
        assert stopped["recovery_authorized"] is False and not stopped["timed_out"]
        state = repository.get_run("retry")["tpe_recovery_reservation"]
        # Damage only this test's owned retry evidence. Neither a missing start
        # nor unreadable journal may erase the consumed budget or invent a bill.
        fault_mode = {"interrupted": plan_fault == "supervised_crash",
                      "uncommitted": plan_fault == "supervised_commit_crash"}
        evidence_paths = [tmp_path / "retry/tpe/retry-start.json",
                          sorted((tmp_path / "retry/tpe/journal").glob("[0-9]*.json"))[-1],
                          tmp_path / "retry/tpe-retry-prepared.json"]
        untouched_record = repository.get_run_with_order("retry")
        for damaged in evidence_paths:
            original_bytes = damaged.read_bytes()
            for missing in (False, True):
                hidden = tmp_path / "retry" / (damaged.name + ".unavailable")
                if missing:
                    damaged.rename(hidden)
                else:
                    damaged.write_bytes(b"{broken-evidence")
                try:
                    before_rejection = _files(tmp_path)
                    with pytest.raises((ValueError, OSError)):
                        settle_retry_supervision(repository, child_request, order, ready, **fault_mode)
                    assert repository.get_run_with_order("retry") == untouched_record
                    assert _files(tmp_path) == before_rejection
                    assert "tpe_supervised_settlement" not in repository.get_run("retry")
                    assert repository.get_run("retry")["tpe_recovery_reservation"]["reserved_epochs"] == 3
                finally:
                    if missing:
                        hidden.rename(damaged)
                    else:
                        damaged.write_bytes(original_bytes)
        if plan_fault in {"supervised_crash", "supervised_commit_crash"}:
            assert state["phase"] == "executing" and stopped["exitcode"] == (87 if plan_fault == "supervised_commit_crash" else 86)
            assert (tmp_path / "retry/tpe/retry-terminal.json").exists() is (plan_fault == "supervised_commit_crash")
        else:
            assert state["phase"] == (terminal_error or "trials_completed") and stopped["exitcode"] == 0
            assert stopped["elapsed_seconds_upper_bound"] >= state["execution_elapsed_seconds"]
            before_inspection = _files(tmp_path)
            report = inspect_retry_settlement(repository, child_request, order, ready)
            assert report["charged_seconds"] == ready["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
            assert report["remaining_seconds"] == max(0., ready["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
            assert not report["settlement_performed"] and not report["recovery_authorized"]
            assert _files(tmp_path) == before_inspection
            saved, replayed = settle_retry_supervision(repository, child_request, order, ready)
            assert saved == {**report, "settlement_performed": True} and not replayed
            assert settle_retry_supervision(repository, child_request, order, ready) == (saved, True)
            repository.upsert_run({**child, "tpe_supervised_settlement": {"charged_seconds": 0}})
            assert repository.get_run("retry")["tpe_supervised_settlement"] == saved
            terminal_path = tmp_path / "retry/tpe/retry-terminal.json"
            original_terminal = terminal_path.read_bytes()
            altered_terminal = json.loads(original_terminal)
            altered_terminal["charged_seconds"] += 1
            terminal_path.write_text(json.dumps(altered_terminal))
            with pytest.raises(ValueError):
                inspect_retry_settlement(repository, child_request, order, ready)
            terminal_path.write_bytes(original_terminal)
        if plan_fault == "supervised_crash":
            with pytest.raises((ValueError, OSError)):
                inspect_retry_settlement(repository, child_request, order, ready)
            from dsnnml.service.tpe_retry_supervision import inspect_interrupted_retry

            before_inspection = _files(tmp_path)
            report = inspect_interrupted_retry(repository, child_request, order, ready)
            assert report["phase"] == "interrupted" and report["execution_seconds_observed"] is None
            assert report["terminal_sha256"] is None and report["reserved_epochs"] == 3
            assert report["charged_seconds"] == ready["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
            assert report["recovery_authorized"] is False and _files(tmp_path) == before_inspection
            saved, replayed = settle_retry_supervision(repository, child_request, order, ready, interrupted=True)
            assert saved == {**report, "settlement_performed": True} and not replayed
            assert settle_retry_supervision(repository, child_request, order, ready, interrupted=True) == (saved, True)
            assert repository.get_run("retry")["tpe_recovery_reservation"]["phase"] == "executing"
            assert not (tmp_path / "retry/tpe/retry-terminal.json").exists()
        if plan_fault == "supervised_commit_crash":
            from dsnnml.service.tpe_retry_supervision import (
                inspect_interrupted_retry,
                inspect_uncommitted_retry,
            )

            with pytest.raises(ValueError):
                inspect_retry_settlement(repository, child_request, order, ready)
            with pytest.raises(ValueError):
                inspect_interrupted_retry(repository, child_request, order, ready)
            report = inspect_uncommitted_retry(repository, child_request, order, ready)
            assert report["phase"] == "commit_uncertain" and report["terminal_phase"] == "trials_completed"
            assert report["recovery_authorized"] is False and report["reserved_epochs"] == 3
            assert report["charged_seconds"] == ready["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
            saved, replayed = settle_retry_supervision(repository, child_request, order, ready, uncommitted=True)
            assert saved == {**report, "settlement_performed": True} and not replayed
            assert settle_retry_supervision(repository, child_request, order, ready, uncommitted=True) == (saved, True)
            assert repository.get_run("retry")["tpe_recovery_reservation"]["phase"] == "executing"
        settled = repository.get_run("retry")["tpe_supervised_settlement"]
        # The owner closes the outer Run; audit must remain readable, while
        # execution/admission of this same Run must not become valid again.
        closed = {**repository.get_run("retry"), "status": "failed"}
        repository.upsert_run(closed)
        (tmp_path / "retry/status.json").write_text(json.dumps(closed))
        assert load_retry_prepared(ReadOnlyRunRepository(repository.db_path), child_request, order) == ready
        mode = {"interrupted": plan_fault == "supervised_crash", "uncommitted": plan_fault == "supervised_commit_crash"}
        assert settle_retry_supervision(repository, child_request, order, ready, **mode) == (settled, True)
        with pytest.raises(ValueError):
            inspect_stopped_tpe_retry(repository, tmp_path, "run", "retry")
        from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry

        with pytest.raises(ValueError):
            execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
        assert _files(root) == source_before
        with pytest.raises(ValueError):
            TPERetryStopRecorder(repository, child_request, order, ready).arm()
        with pytest.raises(ValueError):
            inspect_retry_stopped(child_request, order, {**ready, "reserved_epochs": 99})
        third = {**child, "job_id": "retry-next", "source_job_id": "retry", "attempt": 3,
                 "status": "pending", "retry_request_fingerprint":
                 _fingerprint({"source_job_id": "retry", "reason": "continue"})}
        repository.reserve_retry(source=repository.get_run_with_order("retry"), initial_run=third)
        third["status"] = "running"
        repository.upsert_run(third)
        third_root = tmp_path / "retry-next"
        third_root.mkdir()
        (third_root / "order.json").write_text(json.dumps(order))
        (third_root / "status.json").write_text(json.dumps(third))
        original_get = repository.get_run_with_order
        def missing_settlement(run_id):
            record = original_get(run_id)
            if run_id == "retry":
                record["run"].pop("tpe_supervised_settlement", None)
            return record
        with pytest.MonkeyPatch.context() as patches:
            patches.setattr(repository, "get_run_with_order", missing_settlement)
            with pytest.raises(ValueError, match="supervised settlement"):
                inspect_stopped_tpe_retry(repository, tmp_path, "retry", "retry-next")
        with pytest.MonkeyPatch.context() as patches:
            patches.setattr("dsnnml.service.tpe_retry_authority.inspect_tpe_attempt",
                            lambda *a, **k: pytest.fail("recursive ancestor attempt inspection"))
            direct = inspect_stopped_tpe_retry(repository, tmp_path, "retry", "retry-next")
        assert direct["source_kind"] == "supervised_retry"
        assert direct["charged_seconds"] == settled["charged_seconds"]
        assert direct["reserved_epochs"] == 3
        parent_before = _files(tmp_path / "retry")
        with pytest.MonkeyPatch.context() as patches:
            _forbid_writes(patches)
            reserve_tpe_retry(repository, tmp_path, "retry", "retry-next")
            next_ready = prepare_tpe_retry_dispatch(repository, tmp_path, "retry", "retry-next")
        expected_total = 4 if plan_fault == "supervised_crash" or terminal_error else 3
        assert next_ready["reserved_epochs"] == expected_total
        assert next_ready["charged_seconds"] > settled["charged_seconds"]
        import torch

        steps = []
        original_step = torch.optim.Adam.step
        def third_step(*args, **kwargs):
            steps.append(True)
            return original_step(*args, **kwargs)
        if third_worker:
            context = prepare_tpe_order(order, third_root, "retry-next")["context"]
            next_request = NodeExecutionRequest(f"retry-next:{context.stage_id}:{context.node_id}",
                                               context.envelope, context.runtime)
            next_stop = TPERetryStopRecorder(repository, next_request, order, next_ready)
            next_registry = NodeRunnerRegistry()
            next_registry.register(FunctionNodeRunner("CNNFieldEncoder", _retry_worker))
            output = executor.execute(next_registry, next_request,
                                      before_process_start=next_stop.arm, on_process_stopped=next_stop.record)
            assert output.outputs["phase"] == "trials_completed"
            final, replayed = settle_retry_supervision(repository, next_request, order, next_ready)
            assert final["reserved_epochs"] == expected_total and not replayed
            assert final["charged_seconds"] > settled["charged_seconds"]
            assert settle_retry_supervision(repository, next_request, order, next_ready) == (final, True)
            assert load_retry_prepared(ReadOnlyRunRepository(repository.db_path), next_request, order) == next_ready
            assert not final["recovery_authorized"]
        else:
            with pytest.MonkeyPatch.context() as patches:
                patches.setattr(torch.optim.Adam, "step", third_step)
                patches.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("premature delivery"))
                continued = execute_prepared_tpe_retry(repository, tmp_path, "retry", "retry-next")
            assert len(steps) == (4 if plan_fault == "supervised_crash" or terminal_error else 0)
            assert continued["terminal"]["phase"] == "trials_completed"
            assert continued["terminal"]["reserved_epochs"] == expected_total
            assert not continued["delivery_performed"]
        assert not list(third_root.rglob("*.onnx"))
        from dsnnml.service.tpe_selection import inspect_tpe_selection

        selection_spec = prepare_tpe_order(order, third_root, "retry-next")
        selection_journal = TPEProposalJournal(third_root / "tpe/journal", direct["identity"]).read()
        selection_before = _files(third_root)
        with pytest.MonkeyPatch.context() as patches:
            _forbid_writes(patches)
            selection = inspect_tpe_selection(selection_spec["context"], selection_spec["spec"],
                expected_journal_sha256=selection_journal["sha256"],
                timeout_seconds=selection_spec["timeout_seconds"],
                max_reserved_epochs=selection_spec["max_reserved_epochs"])
        assert selection["selected_trial"] == 1 and not selection["delivery_authorized"]
        assert _files(third_root) == selection_before
        if third_worker:
            from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery

            with pytest.MonkeyPatch.context() as patches:
                _forbid_writes(patches)
                delivery = reserve_tpe_delivery(repository, tmp_path, "retry-next")
            assert delivery["phase"] == "reserved" and not delivery["delivery_authorized"]
            assert delivery["reserved_epochs"] == 4
            assert delivery["charged_seconds"] > final["charged_seconds"]
            assert delivery["selection"]["selected_trial"] == 1
            assert _files(third_root) == selection_before
            from dsnnml.service.tpe_export_supervision import (
                TPEExportStopRecorder,
                settle_export_supervision,
            )
            from tests.service.test_tpe_delivery_reservation import _export_worker

            export_stop = TPEExportStopRecorder(repository, next_request, order, delivery)
            exporters = NodeRunnerRegistry()
            exporters.register(FunctionNodeRunner("CNNFieldEncoder", _export_worker))
            exported = executor.execute(exporters, next_request, before_process_start=export_stop.arm,
                                        on_process_stopped=export_stop.record)
            assert exported.outputs["phase"] == "exported"
            export_bill, replayed = settle_export_supervision(repository, next_request, order)
            assert export_bill["reserved_epochs"] == 4 and not replayed
            assert export_bill["charged_seconds"] > delivery["charged_seconds"]
            assert not export_bill["publication_authorized"]
            assert settle_export_supervision(repository, next_request, order) == (export_bill, True)
            assert {key: value for key, value in _files(third_root).items()
                    if key.startswith("tpe/") or key.startswith("tpe\\")} == {
                        key: value for key, value in selection_before.items()
                        if key.startswith("tpe/") or key.startswith("tpe\\")}
        assert _files(tmp_path / "retry") == parent_before
        assert _files(root) == source_before
        return
    import torch

    from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry

    steps = []
    original_step = torch.optim.Adam.step
    def tracked_step(*args, **kwargs):
        steps.append(True)
        return original_step(*args, **kwargs)
    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(torch.optim.Adam, "step", tracked_step)
        patches.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("retry exported before selection delivery"))
        if plan_fault in {"terminal_publication", "terminal_settlement"}:
            import dsnnml.service.tpe_retry_execution as execution

            publish_terminal = execution._publish
            upsert = repository._upsert_run
            def failed_publish(path, value):
                if path.name == "retry-terminal.json":
                    raise OSError("injected terminal publication failure")
                return publish_terminal(path, value)
            def failed_settle(connection, info):
                upsert(connection, info)
                if info.get("tpe_recovery_reservation", {}).get("phase") in {"trials_completed", "failed"}:
                    raise OSError("injected terminal transaction rollback")
            if plan_fault == "terminal_publication":
                patches.setattr(execution, "_publish", failed_publish)
            else:
                patches.setattr(repository, "_upsert_run", failed_settle)
            with pytest.raises(OSError) as error:
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
            assert error.value.tpe_retry_settlement_error
            assert repository.get_run("retry")["tpe_recovery_reservation"]["phase"] == "executing"
            assert inherited.read()["state"]["history"][-1]["kind"] == "completed"
            terminal = tmp_path / "retry/tpe/retry-terminal.json"
            assert terminal.exists() is (plan_fault == "terminal_settlement")
            assert len(steps) == 4 and _files(root) == source_before
            with pytest.raises(ValueError, match="unused prepared"):
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
            return
        if plan_fault in {"execution_cancel", "completion_before_publish", "completion_after_publish"}:
            from dsnnml.domain.cancellation import CancellationRequested
            from tests.service.test_cnn_resume import _Interrupt

            token = _Interrupt(occurrence=2) if plan_fault == "execution_cancel" else None
            publish = TPEProposalJournal._publish
            def interrupted_publish(self, state):
                if (self.directory == inherited.directory and state["history"]
                        and state["history"][-1]["kind"] == "completed"):
                    if plan_fault == "completion_after_publish":
                        publish(self, state)
                    raise OSError("injected completion publication interruption")
                return publish(self, state)
            if token is None:
                patches.setattr(TPEProposalJournal, "_publish", interrupted_publish)
            with pytest.raises(CancellationRequested if token else OSError):
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry", cancellation_token=token)
            state = repository.get_run("retry")["tpe_recovery_reservation"]
            assert state["phase"] == ("canceled" if token else "failed")
            assert state["reserved_epochs"] == 3
            assert state["charged_seconds"] > ready["charged_seconds"]
            assert len(steps) == (1 if token else 4)
            snapshot = inherited.read()
            assert state["journal_sha256"] == snapshot["sha256"]
            assert snapshot["state"]["history"][-1]["kind"] == (
                "completed" if plan_fault == "completion_after_publish" else "pending")
            pointer = next((tmp_path / "retry/tpe").rglob("*-resume.json"))
            assert json.loads(pointer.read_text())["completed_epoch"] == (1 if token else 2)
            assert _files(root) == source_before
            with pytest.raises(ValueError, match="unused prepared"):
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
            return
        if plan_fault == "next_budget":
            with pytest.raises(TimeoutError, match="cumulative epoch"):
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
            state = repository.get_run("retry")["tpe_recovery_reservation"]
            assert state["phase"] == "failed" and state["reserved_epochs"] == 3
            assert len(steps) == 4  # No updates for the second candidate.
            with pytest.raises(ValueError, match="unused prepared"):
                execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
            return
        continued = execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
    assert len(steps) == (0 if expected_epoch == 2 else 12 if plan_fault == "next_candidate" else 4)
    assert continued["terminal"]["phase"] == "trials_completed"
    assert continued["terminal"]["reserved_epochs"] == (5 if plan_fault == "next_candidate" else 4 - expected_epoch)
    assert continued["terminal"]["charged_seconds"] > ready["charged_seconds"]
    assert continued["journal"]["state"]["history"][-1]["kind"] == "completed"
    assert not continued["delivery_performed"]
    assert _files(root) == source_before
    with pytest.raises(ValueError, match="unused prepared"):
        execute_prepared_tpe_retry(repository, tmp_path, "run", "retry")
    exit_path = root / "tpe-supervised-exit.json"
    altered = json.loads(exit_path.read_text())
    altered["stopped"]["elapsed_seconds"] = 0.
    exit_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="does not bound"):
        inspect_stopped_tpe_retry(ReadOnlyRunRepository(repository.db_path), tmp_path, "run", "retry")
