"""TPE manager integration; never fall through to generic lifecycle writes."""

import logging
import os
import sys

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.tpe_cancellation import (
    DurableTPECancellation,
    _load,
    observe_cancellation_binding,
    request_tpe_cancellation,
)
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT, SEEDED_CONTRACT
from dsnnml.service.tpe_queue import (
    prepare_queued_multi_retry,
    prepare_queued_seeded_retry,
    transition_queued_multi_retry,
    transition_queued_multi_root,
    transition_queued_seeded_retry,
    transition_queued_seeded_root,
    transition_queued_tpe_run,
)
from dsnnml.service.tpe_unstarted import close_unstarted_multi_tpe_run, close_unstarted_tpe_run

LOGGER = logging.getLogger(__name__)


def _queue(run):
    if run.get("internal_execution_contract") == MULTI_CONTRACT:
        return transition_queued_multi_retry if run.get("source_job_id") else transition_queued_multi_root
    if run.get("internal_execution_contract") == SEEDED_CONTRACT:
        return transition_queued_seeded_retry if run.get("source_job_id") else transition_queued_seeded_root
    return transition_queued_tpe_run


def enqueue_registered_seeded_retry(manager, run_id):
    """Internal first dispatch only; no generic persistence or restart replay."""
    return _enqueue_registered_retry(manager, run_id, prepare_queued_seeded_retry)


def enqueue_registered_multi_retry(manager, run_id):
    """Internal admitted vector retry; no generic persistence or replay launch."""
    return _enqueue_registered_retry(manager, run_id, prepare_queued_multi_retry)


def _enqueue_registered_retry(manager, run_id, prepare):
    require_tpe_runtime(manager)
    with manager._lock:
        if run_id in manager._jobs or run_id in manager._futures or run_id in manager._cancel_tokens:
            raise OrderConflictError("TPE child already locally owned; explicit coordination required")
        result = prepare(manager._orders, manager.jobs_dir, run_id)
        run = result["run"]
        order = manager._orders.get_run_with_order(run_id)["order"]
        token = CancellationToken()
        manager._jobs[run_id] = run
        manager._cancel_tokens[run_id] = token
        try:
            manager._futures[run_id] = manager._pool.submit(manager._run, run_id, run["device"],
                dict(run["delivery_options"]), order, run["source_job_id"], token)
        except Exception:
            manager._cancel_tokens.pop(run_id, None)
            manager._futures.pop(run_id, None)
            raise
        return dict(run)


def load_owned_completion(repository, jobs_root, run_id):
    """Choose the contract-specific proof; never dispatch an unfinished root."""
    run = repository.get_run(run_id)
    if not run or run.get("status") != "succeeded":
        raise ValueError("TPE read requires committed success")
    if run.get("internal_execution_contract") == MULTI_CONTRACT:
        from dsnnml.service.tpe_completion import load_completed_multi_tpe_run

        return load_completed_multi_tpe_run(repository, jobs_root, run_id)
    if run.get("internal_execution_contract") == SEEDED_CONTRACT:
        if run.get("source_job_id"):
            from dsnnml.service.tpe_seed_completion import load_completed_seeded_run

            completed = load_completed_seeded_run(repository, jobs_root, run_id)
            if completed["run"] != run:
                raise ValueError("seeded child completed read changed its authority")
            return completed
        from dsnnml.service.tpe_seed_root_finalization import load_completed_root_run
        from dsnnml.service.tpe_seed_root_finalization_supervision import (
            execute_owned_root_finalization,
        )
        stopped = execute_owned_root_finalization(repository, jobs_root, run_id)
        if stopped.get("already_completed") is not True or stopped["run"] != run:
            raise ValueError("seeded completed read changed its authority")
        return load_completed_root_run(repository, jobs_root, run_id)
    if run.get("internal_execution_contract") != CONTRACT:
        raise ValueError("unsupported TPE completion contract")
    from dsnnml.service.tpe_completion import load_completed_tpe_run

    completed = load_completed_tpe_run(repository, jobs_root, run_id)
    if sys.platform.startswith("linux"):
        from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization

        stopped = execute_owned_finalization(repository, jobs_root, run_id)
        if stopped.get("already_completed") is not True or stopped["run"] != completed["run"]:
            raise ValueError("Linux completed read differs from original supervised success")
    return completed


class TPERuntimeUnavailable(ValueError):
    """Known runtime gate rejection; callers must not expose its raw detail."""


def require_tpe_runtime(manager):
    """Pre-dispatch dependency gate, not public admission or model validation."""
    if (os.name != "nt" or manager._execution_mode != "thread"
            or type(manager._runner) is not DefaultJobRunner or not manager._runner._enable_node_processes):
        raise TPERuntimeUnavailable("TPE requires Windows thread manager with default owned node processes")
    return _dependency_versions()


def _dependency_versions():
    """Observe actual imports in this process; no manager or Run is created."""
    from importlib import import_module

    versions = {}
    for name in ("optuna", "torch", "numpy", "onnx", "onnxruntime"):
        try:
            module = import_module(name)
        except (ImportError, OSError) as exc:
            raise TPERuntimeUnavailable("TPE runtime dependency unavailable: " + name) from exc
        versions[name] = getattr(module, "__version__", "unknown")
        if name == "optuna" and versions[name] != "4.5.0":
            raise TPERuntimeUnavailable("TPE requires approved Optuna 4.5.0; no sampler fallback")
        if name == "onnxruntime" and "CPUExecutionProvider" not in module.get_available_providers():
            raise TPERuntimeUnavailable("TPE requires ONNX Runtime CPUExecutionProvider")
    return versions


def execute_owned(manager, run_id, token):
    """Called instead of the manager's generic _run, including its finally."""
    try:
        require_tpe_runtime(manager)
        with manager._lock:
            result = _queue(manager._orders.get_run(run_id))(manager._orders, manager.jobs_dir, run_id,
                start=not token.is_requested, reason=token.reason if token.is_requested else "")
            manager._jobs[run_id] = result["run"]
        if result["dispatch_authorized"]:
            if result["run"].get("internal_execution_contract") == MULTI_CONTRACT:
                from dsnnml.service.tpe_multi_lifecycle import execute_multi_tpe_lifecycle

                execute_multi_tpe_lifecycle(manager._orders, manager.jobs_dir, run_id, cancellation_token=token)
            elif result["run"].get("internal_execution_contract") == SEEDED_CONTRACT:
                from dsnnml.service.tpe_seed_root_lifecycle import execute_seeded_root_lifecycle
                durable = DurableTPECancellation(manager._orders, manager.jobs_dir, run_id, token)
                if result["run"].get("source_job_id"):
                    from dsnnml.service.tpe_seed_retry_lifecycle import (
                        execute_seeded_retry_lifecycle,
                    )
                    execute_seeded_retry_lifecycle(manager._orders, manager.jobs_dir,
                        result["run"]["source_job_id"], run_id, cancellation_token=durable)
                else:
                    execute_seeded_root_lifecycle(manager._orders, manager.jobs_dir, run_id, cancellation_token=durable)
            else:
                execute_tpe_lifecycle(manager._orders, manager.jobs_dir, run_id, cancellation_token=token)
    except Exception:
        LOGGER.exception("TPE Run %s requires owner coordination; retaining authority and evidence", run_id)
    finally:
        with manager._lock:
            current = manager._orders.get_run(run_id)
            if current is not None:
                manager._jobs[run_id] = current
            manager._futures.pop(run_id, None)
            manager._cancel_tokens.pop(run_id, None)


def cancel_owned_locked(manager, run_id, token, future, reason):
    """Manager lock is held; pending cancel and worker start cannot both win."""
    run = manager._orders.get_run(run_id)
    _require_cancelable(run)
    if run["status"] == "pending":
        result = _queue(run)(manager._orders, manager.jobs_dir, run_id, start=False, reason=reason)
        token.request(reason)
        manager._jobs[run_id] = result["run"]
        if future is not None and future.cancel():
            manager._futures.pop(run_id, None)
            manager._cancel_tokens.pop(run_id, None)
        return result["run"]
    try:
        request = request_tpe_cancellation(manager._orders, manager.jobs_dir, run_id, reason=reason)
    except ValueError:
        # A terminal commit can win after the initial read, before the request CAS.
        _require_cancelable(manager._orders.get_run(run_id))
        raise
    token.request(request["request"]["reason"])
    # Presentation only. These fields never enter authority snapshots.
    return {**run, "cancel_requested": True, "cancel_reason": token.reason}


def _require_cancelable(run):
    from dsnnml.service.job_manager import JobNotCancelableError

    if run is None or run.get("status") not in ("pending", "running"):
        raise JobNotCancelableError("TPE Run is no longer pending or running")


def observe_owned_locked(manager, run_id):
    """Read-only local ownership hint, never recovery/stop evidence or authority."""
    record = manager._orders.get_run_with_order(run_id)
    if not record or record["run"].get("internal_execution_contract") not in {CONTRACT, SEEDED_CONTRACT, MULTI_CONTRACT}:
        return None
    run = record["run"]
    future = manager._futures.get(run_id)
    active = future is not None and not future.done() and run_id in manager._cancel_tokens
    request_status = "absent"
    try:
        root, binding = observe_cancellation_binding(manager._orders, manager.jobs_dir, record)
        if os.path.lexists(root / "cancel-request.json"):
            _load(root / "cancel-request.json", binding)
            request_status = "recorded"
    except (OSError, ValueError, KeyError, TypeError):
        request_status = "unreadable"
    return {
        "scope": "local_tpe_owner", "observed_status": run["status"],
        "owner_active": active, "cancel_request_status": request_status,
        "cancel_requested": None if request_status == "unreadable" else request_status == "recorded",
        "coordination_required": request_status == "unreadable" or (
            run["status"] in ("pending", "running", "canceling") and not active),
    }


def reconcile_unstarted(manager, info):
    """Never relaunch or infer a stopped process from an orphaned status."""
    if info.get("internal_execution_contract") == SEEDED_CONTRACT:
        # Retain every seeded authority until its owning reconciliation exists.
        # No generic orphan failure, relaunch or receipt fabrication on restart.
        return
    if info.get("status") in ("failed", "canceled"):
        try:
            reconcile_terminal(manager, info)
        except Exception:
            LOGGER.exception("TPE terminal replica unresolved for %s; preserving evidence", info["job_id"])
        return
    if info.get("status") != "running":
        return  # Pending/terminal replay needs its separate admission/closure proof.
    run_id = info["job_id"]
    root = manager.jobs_dir / run_id
    try:
        if any(p.name.startswith("tpe") for p in root.iterdir()):
            if (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
                    and os.path.lexists(root / "tpe-export-supervision-start.json")):
                from dsnnml.service.linux_tpe_reconcile import reconcile_export_interruption
                reconcile_export_interruption(manager._orders, manager.jobs_dir, run_id)
            elif (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
                    and os.path.lexists(root / "tpe-selection-start.json")):
                from dsnnml.service.linux_tpe_reconcile import reconcile_selection_interruption
                reconcile_selection_interruption(manager._orders, manager.jobs_dir, run_id)
            elif (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
                    and not info.get("source_job_id") and not any(k.startswith("tpe_") for k in info)
                    and os.path.lexists(root / ".linux-tpe-stages")):
                from dsnnml.service.linux_tpe_reconcile import reconcile_root_interruption
                reconcile_root_interruption(manager._orders, manager.jobs_dir, run_id)
            elif (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
                    and info.get("source_job_id") and os.path.lexists(root / "tpe-retry-supervision-start.json")):
                from dsnnml.service.linux_tpe_reconcile import reconcile_training_interruption
                reconcile_training_interruption(manager._orders, manager.jobs_dir, run_id)
            elif (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
                    and info.get("source_job_id") and os.path.lexists(root / "tpe-retry-verification-start.json")):
                from dsnnml.service.linux_tpe_reconcile import reconcile_preparation_interruption
                stage = "preparation" if os.path.lexists(root / "tpe-retry-preparation-start.json") else "verification"
                reconcile_preparation_interruption(manager._orders, manager.jobs_dir, run_id, stage=stage)
            return
        if os.path.lexists(root / "queue-transition.json"):
            result = _queue(info)(manager._orders, manager.jobs_dir, run_id, start=True)
            if result["dispatch_authorized"]:
                raise ValueError("restart must not acquire new dispatch permission")
        token = DurableTPECancellation(manager._orders, manager.jobs_dir, run_id)
        close = close_unstarted_multi_tpe_run if info.get("internal_execution_contract") == MULTI_CONTRACT else close_unstarted_tpe_run
        close(manager._orders, manager.jobs_dir, run_id, canceled=token.is_requested,
                                reason="service restart before first worker")
    except Exception:
        LOGGER.exception("TPE restart coordination unresolved for %s; preserving evidence", run_id)


def reconcile_terminal(manager, info):
    """Replay only one existing stopped closure; never synthesize a new intent."""
    from functools import partial

    from dsnnml.service import tpe_failure_completion as failure
    from dsnnml.service import tpe_stage_cancellation as stage
    from dsnnml.service.linux_tpe_preexport import close_preexport_failure
    from dsnnml.service.tpe_attempt_evidence import _read
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_selection_supervision import close_selection_failure

    run_id = info["job_id"]
    root = manager.jobs_dir / run_id
    multi = info.get("internal_execution_contract") == MULTI_CONTRACT
    if (info.get("internal_execution_contract") not in {CONTRACT, MULTI_CONTRACT}
            or info.get("status") not in ("failed", "canceled")
            or manager._orders.get_run(run_id) != info):
        raise ValueError("terminal coordination requires its current stopped TPE Run")
    if root.resolve(strict=True) != root:
        raise ValueError("terminal workspace redirected")
    if _read(root / "status.json") == _bytes(info):
        # No mutation is needed. This is NOT artifact, recovery or publication
        # validation; those consumers must still use their complete inspectors.
        return
    if (sys.platform.startswith("linux") and info.get("internal_execution_contract") == CONTRACT
            and "tpe_selection_settlement" in info
            and isinstance(info.get("tpe_export_settlement"), dict)
            and info["tpe_export_settlement"].get("phase") == "interrupted"):
        # The running export takeover is qualified separately. Until the
        # committed-replica path has its own pre-write stop/cost proof, generic
        # replication must not write status first and validate evidence later.
        raise ValueError("interrupted selected export replica requires qualified pre-write proof")
    handlers = {
        "tpe-selection-failure-completion": close_selection_failure,
        "tpe-preexport-failure-completion": close_preexport_failure,
        "tpe-failure-completion": failure.close_training_retry_failure,
        "tpe-delivery-failure-completion": failure.close_delivery_failure,
        "tpe-root-failure-completion": failure.close_root_training_failure,
        "tpe-root-interruption-completion": failure.close_root_training_interruption,
        "tpe-training-cancellation-completion": failure.close_training_retry_cancellation,
        "tpe-delivery-cancellation-completion": failure.close_delivery_cancellation,
        "tpe-root-cancellation-completion": failure.close_root_training_cancellation,
        "tpe-prepublication-cancellation-completion": stage.close_prepublication_cancellation,
        "tpe-preexport-cancellation-completion": stage.close_preexport_cancellation,
        "tpe-pretraining-cancellation-completion": stage.close_pretraining_cancellation,
        "tpe-recovery-preexport-cancellation-completion": stage.close_recovery_preexport_cancellation,
        "tpe-preimport-cancellation-completion": stage.close_preimport_cancellation,
        "tpe-postpublication-cancellation-completion": stage.close_postpublication_cancellation,
        "unstarted-failed-completion": partial(close_unstarted_tpe_run, canceled=False),
        "unstarted-canceled-completion": partial(close_unstarted_tpe_run, canceled=True),
    }
    keywords = {name: "reason" if "cancellation" in name or name.startswith("unstarted-") else "error"
                for name in handlers}
    if multi:
        from dsnnml.service.tpe_completion import close_multi_tpe_finalization_failure

        handlers = {
            "tpe-failure-completion": failure.close_multi_training_retry_failure,
            "tpe-delivery-failure-completion": failure.close_multi_delivery_failure,
            "tpe-root-failure-completion": failure.close_multi_root_training_failure,
            "tpe-root-interruption-completion": partial(failure.close_multi_root_training_failure, mode="interrupted"),
            "tpe-training-cancellation-completion": partial(failure.close_multi_training_retry_failure, canceled=True),
            "tpe-delivery-cancellation-completion": partial(failure.close_multi_delivery_failure, canceled=True),
            "tpe-root-cancellation-completion": partial(failure.close_multi_root_training_failure, mode="canceled"),
            "tpe-finalization-failure-completion": close_multi_tpe_finalization_failure,
        }
        keywords = dict.fromkeys(handlers, "error")
        for outcome in ("failed", "canceled"):
            name = f"unstarted-{outcome}-completion"
            handlers[name] = partial(close_unstarted_multi_tpe_run, canceled=outcome == "canceled")
            keywords[name] = "reason"
        for gap in stage._multi_gap_checks():
            for decision, close in (("cancellation", stage.close_multi_stage_cancellation),
                                    ("exhaustion", stage.close_multi_stage_exhaustion)):
                name = f"tpe-{gap}-{decision}-completion"
                handlers[name] = partial(close, stage=gap)
                keywords[name] = "reason"
    found = [name for name in handlers if os.path.lexists(root / name)]
    if len(found) > 1:
        raise ValueError("ambiguous TPE terminal closure intents")
    if found:
        name = found[0]
        if not os.path.lexists(root / name / "entry.json"):
            raise ValueError("terminal closure lacks its existing intent")
        keyword = keywords[name]
        final, reused = handlers[name](manager._orders, manager.jobs_dir, run_id,
                                      **{keyword: info.get("error", "")})
        if not reused or final != info:
            raise ValueError("terminal replay changed its committed lifecycle")
    elif info["status"] == "canceled" and os.path.lexists(root / "queue-transition.json"):
        result = _queue(info)(manager._orders, manager.jobs_dir, run_id,
                                          start=False, reason=info.get("cancel_reason", ""))
        if result["dispatch_authorized"] or not result["reused"] or result["run"] != info:
            raise ValueError("queue cancellation replay changed its committed lifecycle")
