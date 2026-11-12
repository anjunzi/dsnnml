"""Internal vector lifecycle: proved terminal state or retained owner reconciliation.

Not a public admission API. A completed stage with exhausted remaining budget
does not fabricate a cancellation or an unstarted worker's failure receipt.
"""

import os
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_failure_completion as closing
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cancellation import DurableTPECancellation
from dsnnml.service.tpe_completion import (
    close_multi_tpe_finalization_failure,
    complete_multi_tpe_run,
    load_completed_multi_tpe_run,
)
from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved, _entry
from dsnnml.service.tpe_stage_cancellation import (
    close_multi_stage_cancellation,
    close_multi_stage_exhaustion,
)
from dsnnml.service.tpe_unstarted import close_unstarted_multi_tpe_run


def _close_stopped(repository, jobs_root, run_id, error, cancel_requested):
    """Route to numerical proof readers; a selected route is never approval."""
    run = repository.get_run(run_id)
    root = Path(jobs_root).absolute() / run_id
    reason = (str(error) or type(error).__name__)[:1024]
    if "tpe_completion" in run:
        return load_completed_multi_tpe_run(repository, jobs_root, run_id)["run"]
    if "tpe_finalization" in run:
        return close_multi_tpe_finalization_failure(repository, jobs_root, run_id, error=reason)[0]
    publication = run.get("tpe_publication_settlement", {})
    export = run.get("tpe_recovery_export_settlement", run.get("tpe_export_settlement", {}))
    training = run.get("tpe_supervised_settlement", {})
    preparation = run.get("tpe_preparation_settlement", run.get("tpe_retry_preparation_settlement", {}))
    cancel_bill = any(b.get("phase") == "canceled" or (
        b.get("phase") == "failed" and b.get("error_type") == "CancellationRequested")
        for b in (publication, export, training, preparation))
    canceled = cancel_requested or isinstance(error, CancellationRequested) or cancel_bill
    if not any(k.startswith("tpe_") for k in run) and not any(p.name.startswith("tpe") for p in root.iterdir()):
        return close_unstarted_multi_tpe_run(repository, jobs_root, run_id, canceled=canceled, reason=reason)[0]
    if canceled:
        stage = None
        if publication.get("phase") == "published":
            stage = "postpublication"
        elif publication or export and export.get("phase") != "exported" or "tpe_preparation_settlement" in run:
            return closing.close_multi_delivery_failure(repository, jobs_root, run_id, error=reason, canceled=True)[0]
        elif export.get("phase") == "exported":
            stage = "prepublication"
        elif preparation or training and training.get("phase") != "trials_completed":
            return closing.close_multi_training_retry_failure(repository, jobs_root, run_id, error=reason, canceled=True)[0]
        elif run.get("tpe_delivery_recovery", {}).get("phase") == "prepared":
            stage = "recovery-preexport"
        elif run.get("tpe_recovery_reservation", {}).get("phase") == "prepared":
            stage = "pretraining"
        elif any(run.get(k, {}).get("phase") == "reserved" for k in ("tpe_delivery_recovery", "tpe_recovery_reservation")):
            stage = "preimport"
        elif training.get("phase") == "trials_completed" or "tpe_delivery_reservation" in run:
            stage = "preexport"
        elif not run.get("source_job_id"):
            terminal = _decode(_read(root / "tpe/attempt-terminal.json"))
            if terminal.get("phase") == "trials_completed":
                stage = "preexport"
            else:
                return closing.close_multi_root_training_failure(
                    repository, jobs_root, run_id, error=reason, mode="canceled")[0]
        else:
            raise ValueError("vector canceled retry lacks a protected settled outcome")
        return close_multi_stage_cancellation(repository, jobs_root, run_id, stage=stage, reason=reason)[0]
    stage = None
    if publication.get("phase") == "published":
        stage = "postpublication"
    elif not publication and export.get("phase") == "exported":
        stage = "prepublication"
    elif not (publication or export or preparation) and (not training or training.get("phase") == "trials_completed"):
        if run.get("tpe_delivery_recovery", {}).get("phase") == "prepared":
            stage = "recovery-preexport"
        elif run.get("tpe_recovery_reservation", {}).get("phase") == "prepared":
            stage = "pretraining"
        elif any(run.get(k, {}).get("phase") == "reserved" for k in ("tpe_delivery_recovery", "tpe_recovery_reservation")):
            stage = "preimport"
        elif training.get("phase") == "trials_completed" or "tpe_delivery_reservation" in run:
            stage = "preexport"
        elif not run.get("source_job_id") and os.path.lexists(root / "tpe/attempt-terminal.json"):
            if _decode(_read(root / "tpe/attempt-terminal.json")).get("phase") == "trials_completed":
                stage = "preexport"
    if stage is not None:
        return close_multi_stage_exhaustion(repository, jobs_root, run_id, stage=stage, reason=reason)[0]
    if publication or export or "tpe_preparation_settlement" in run:
        return closing.close_multi_delivery_failure(repository, jobs_root, run_id, error=reason)[0]
    if preparation or training:
        return closing.close_multi_training_retry_failure(repository, jobs_root, run_id, error=reason)[0]
    if not run.get("source_job_id"):
        mode = "failed" if os.path.lexists(root / "tpe/attempt-terminal.json") else "interrupted"
        return closing.close_multi_root_training_failure(repository, jobs_root, run_id, error=reason, mode=mode)[0]
    raise ValueError("vector stopped retry lacks a protected settled outcome")


def execute_multi_tpe_lifecycle(repository, jobs_root, run_id, *, cancellation_token=None):
    """Own one fresh invocation; never relaunch a used Run or discard evidence."""
    execute = _entry(repository, jobs_root, run_id, _multi=True)
    token = DurableTPECancellation(repository, jobs_root, run_id, cancellation_token)
    try:
        token.raise_if_requested("tpe_multi_lifecycle_before_dispatch")
        execute(repository, jobs_root, run_id, cancellation_token=token)
        return complete_multi_tpe_run(repository, jobs_root, run_id, cancellation_token=token)[0]
    except Exception as error:
        try:
            return _close_stopped(repository, jobs_root, run_id, error, token.is_requested)
        except Exception as closure_error:
            unresolved = TPELifecycleUnresolved("vector TPE lifecycle requires owner reconciliation; evidence retained")
            unresolved.execution_error = error
            unresolved.closure_error = closure_error
            raise unresolved from error
