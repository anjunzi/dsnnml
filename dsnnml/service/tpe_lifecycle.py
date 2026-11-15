"""One owning invocation from fresh running admission to proved terminal state.

Internal only. Unknown stops raise without generic status writes or quarantine.
The manager must not apply its generic acceptance, persistence or cleanup path.
"""

import copy
import os
import sys
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_failure_completion as closing
from dsnnml.service import tpe_stage_cancellation as gaps
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)


class TPELifecycleUnresolved(RuntimeError):
    """The owner must retain evidence and reconcile; no terminal state implied."""


def _entry(repository, jobs_root, run_id, *, _multi=False):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != "running" or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or any(k.startswith("tpe_") for k in run)):
        raise ValueError("TPE lifecycle requires a fresh registered running CPU attempt")
    authorities = capture_delivery_authorities(repository, before, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("TPE lifecycle workspace redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    if (_decode(raw_order) != before["order"] or _decode(raw_status) != run
            or any(p.name.startswith("tpe") for p in root.iterdir())):
        raise ValueError("TPE lifecycle cannot relaunch or redirect an existing attempt")
    (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)
    check_delivery_authorities(repository, authorities)
    if (_read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status
            or any(p.name.startswith("tpe") for p in root.iterdir())):
        raise ValueError("TPE lifecycle entry evidence changed during preflight")
    if len(authorities) == 1:
        if _multi:
            from dsnnml.service.tpe_multi_root_dispatch import execute_multi_root_delivery

            return execute_multi_root_delivery
        from dsnnml.service.tpe_root_dispatch import execute_root_delivery

        return execute_root_delivery
    source = authorities[-2]["run"]
    from dsnnml.service.linux_tpe_preexport import completed_training_gap

    if completed_training_gap(source) or any(k in source for k in (
            "tpe_delivery_reservation", "tpe_export_settlement", "tpe_delivery_recovery",
            "tpe_publication", "tpe_publication_settlement")):
        if _multi:
            from dsnnml.service.tpe_multi_delivery_dispatch import execute_multi_delivery_retry

            return execute_multi_delivery_retry
        from dsnnml.service.tpe_delivery_dispatch import execute_delivery_retry

        return execute_delivery_retry
    if _multi:
        from dsnnml.service.tpe_multi_training_dispatch import execute_multi_training_retry_delivery

        return execute_multi_training_retry_delivery
    from dsnnml.service.tpe_training_dispatch import execute_training_retry_delivery

    return execute_training_retry_delivery


def _close_stopped(repository, jobs_root, run_id, error, cancel_requested):
    run = repository.get_run(run_id)
    root = Path(jobs_root).absolute() / run_id
    reason = (str(error) or type(error).__name__)[:1024]
    owned_linux = sys.platform.startswith("linux") and run.get("internal_execution_contract") == CONTRACT
    if "tpe_completion" in run:
        if owned_linux:
            from dsnnml.service.tpe_manager import load_owned_completion

            return load_owned_completion(repository, jobs_root, run_id)["run"]
        return load_completed_tpe_run(repository, jobs_root, run_id)["run"]
    if "tpe_finalization" in run or owned_linux and os.path.lexists(root / "tpe-finalization-start.json"):
        from dsnnml.service.tpe_completion import close_tpe_finalization_failure

        if owned_linux:
            from dsnnml.service.tpe_finalization_supervision import settle_interrupted_finalization
            from dsnnml.service.tpe_selection_supervision import _request_for

            order = repository.get_run_with_order(run_id)["order"]
            settle_interrupted_finalization(repository, _request_for(root, order), order)
        return close_tpe_finalization_failure(repository, jobs_root, run_id, error=reason)[0]
    if owned_linux and os.path.lexists(root / "tpe-selection-start.json"):
        selection = run.get("tpe_selection_settlement", {})
        if selection.get("phase") in {"interrupted", "failed", "canceled"}:
            from dsnnml.service.tpe_selection_supervision import close_selection_failure

            return close_selection_failure(repository, jobs_root, run_id, error=reason)[0]
        if selection.get("phase") != "selected":
            raise ValueError("selection lacks a proved stopped settlement; preserve original evidence")
    publication = run.get("tpe_publication_settlement", {})
    export = run.get("tpe_recovery_export_settlement", run.get("tpe_export_settlement", {}))
    training = run.get("tpe_supervised_settlement", {})
    preparation = run.get("tpe_preparation_settlement", run.get("tpe_retry_preparation_settlement", {}))
    cancel_bill = any(b.get("phase") == "canceled" or (
        b.get("phase") == "failed" and b.get("error_type") == "CancellationRequested")
        for b in (publication, export, training, preparation))
    canceled = cancel_requested or isinstance(error, CancellationRequested) or cancel_bill
    if not any(k.startswith("tpe_") for k in run) and not any(p.name.startswith("tpe") for p in root.iterdir()):
        from dsnnml.service.tpe_unstarted import close_unstarted_tpe_run

        return close_unstarted_tpe_run(repository, jobs_root, run_id, canceled=canceled, reason=reason)[0]
    if canceled:
        if publication.get("phase") == "published":
            close = gaps.close_postpublication_cancellation
        elif publication or export and export.get("phase") != "exported" or "tpe_preparation_settlement" in run:
            close = closing.close_delivery_cancellation
        elif export.get("phase") == "exported":
            close = gaps.close_prepublication_cancellation
        elif preparation or training and training.get("phase") != "trials_completed":
            close = closing.close_training_retry_cancellation
        elif run.get("tpe_delivery_recovery", {}).get("phase") == "prepared":
            close = gaps.close_recovery_preexport_cancellation
        elif run.get("tpe_recovery_reservation", {}).get("phase") == "prepared":
            close = gaps.close_pretraining_cancellation
        elif any(run.get(k, {}).get("phase") == "reserved" for k in ("tpe_delivery_recovery", "tpe_recovery_reservation")):
            close = gaps.close_preimport_cancellation
        elif training.get("phase") == "trials_completed" or "tpe_delivery_reservation" in run:
            close = gaps.close_preexport_cancellation
        else:
            terminal = _decode(_read(root / "tpe/attempt-terminal.json"))
            close = (gaps.close_preexport_cancellation if terminal.get("phase") == "trials_completed"
                     else closing.close_root_training_cancellation)
        return close(repository, jobs_root, run_id, reason=reason)[0]
    if publication or export or "tpe_preparation_settlement" in run:
        close = closing.close_delivery_failure
    elif preparation or training:
        close = closing.close_training_retry_failure
    elif not run.get("source_job_id"):
        close = (closing.close_root_training_failure if os.path.lexists(root / "tpe/attempt-terminal.json")
                 else closing.close_root_training_interruption)
    else:
        raise ValueError("TPE stopped retry lacks a protected settled outcome")
    return close(repository, jobs_root, run_id, error=reason)[0]


def execute_tpe_lifecycle(repository, jobs_root, run_id, *, cancellation_token=None):
    """Return a proved terminal Run, or raise with original and closure errors.

    Admission and queued/running transition belong to the owner. Never call this
    to resume a used workspace. Cancellation does not cancel stopped accounting.
    """
    execute = _entry(repository, jobs_root, run_id)
    from dsnnml.service.tpe_cancellation import DurableTPECancellation

    cancellation_token = DurableTPECancellation(repository, jobs_root, run_id, cancellation_token)
    try:
        execute(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        if sys.platform.startswith("linux"):
            from dsnnml.service.tpe_finalization_supervision import execute_owned_finalization

            return execute_owned_finalization(repository, jobs_root, run_id, cancellation_token=cancellation_token)["run"]
        return complete_tpe_run(repository, jobs_root, run_id, cancellation_token=cancellation_token)[0]
    except Exception as error:
        try:
            return _close_stopped(repository, jobs_root, run_id, error,
                                  cancellation_token is not None and cancellation_token.is_requested)
        except Exception as closure_error:
            unresolved = TPELifecycleUnresolved("TPE lifecycle requires owner reconciliation; evidence retained")
            unresolved.execution_error = error
            unresolved.closure_error = closure_error
            raise unresolved from error
