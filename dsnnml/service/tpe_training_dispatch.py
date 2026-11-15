"""One-shot supervised CPU training recovery and optional delivery; no Run close."""

import copy
import os
import sys
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_delivery_execution import execute_reserved_tpe_delivery
from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery
from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder, settle_export_supervision
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_publication import (
    TPEPublicationStopRecorder,
    load_published_tpe_delivery,
    publish_tpe_delivery,
    settle_publication_supervision,
)
from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry
from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch
from dsnnml.service.tpe_retry_preparation_supervision import (
    TPERetryPreparationStopRecorder,
    seal_retry_import_success,
    seal_retry_verification_success,
    settle_retry_preparation_failure,
)
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_tpe_retry
from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder, settle_retry_supervision
from dsnnml.service.tpe_root_dispatch import _execute
from dsnnml.service.tpe_root_dispatch import _settle_failure as _settle_delivery_failure
from dsnnml.service.tpe_supervision import inspect_multi_tpe_stopped, inspect_tpe_stopped


def _retry(repository, jobs_root, run_id, *, _multi=False):
    record = copy.deepcopy(repository.get_run_with_order(run_id))
    run = record.get("run", {}) if isinstance(record, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != "running" or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT) or not run.get("source_job_id")):
        raise ValueError("training dispatch requires its registered running CPU retry")
    ancestors = capture_delivery_authorities(repository, record, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if len(ancestors) < 2 or any(key in ancestors[-2]["run"] for key in ("tpe_delivery_reservation", "tpe_delivery_recovery")):
        raise ValueError("training dispatch requires a failed training source, not delivery recovery")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root or _decode(_read(root / "order.json")) != record["order"]:
        raise ValueError("training dispatch workspace or frozen order differs")
    compiled = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(record["order"], root, run_id)
    return record, ancestors[-2], root, compiled


def _worker(context, *, _multi=False):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    _, source, root, compiled = _retry(repository, root.parent, root.name, _multi=_multi)
    if context.envelope.to_dict() != compiled["context"].envelope.to_dict():
        raise ValueError("training retry worker request differs from immutable order")
    return repository, root, source["run"]["job_id"]


def _verification_worker(context):
    repository, root, source_id = _worker(context)
    return NodeExecutionResult(outputs=reserve_tpe_retry(repository, root.parent, source_id, root.name,
                                                        cancellation_token=context.cancellation_token))


def _preparation_worker(context):
    repository, root, source_id = _worker(context)
    return NodeExecutionResult(outputs=prepare_tpe_retry_dispatch(repository, root.parent, source_id, root.name,
                                                                cancellation_token=context.cancellation_token))


def _training_worker(context):
    repository, root, source_id = _worker(context)
    result = execute_prepared_tpe_retry(repository, root.parent, source_id, root.name,
                                         cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _export_worker(context):
    repository, root, _ = _worker(context)
    result = execute_reserved_tpe_delivery(repository, root.parent, root.name,
                                          cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _publication_worker(context):
    repository, root, _ = _worker(context)
    return publish_tpe_delivery(repository, root.parent, root.name,
                               cancellation_token=context.cancellation_token)


def _verification_seconds(source, jobs_root, limit, *, _multi=False):
    """Bound the proof worker using pinned owner evidence, not a numerical grant."""
    run = source["run"]
    fields = [key for key in ("tpe_supervised_settlement", "tpe_retry_preparation_settlement") if key in run]
    if fields:
        bill = run[fields[0]]
        if (len(fields) != 1 or not isinstance(bill, dict) or bill.get("child_run_id") != run["job_id"]
                or bill.get("settlement_performed") is not True or bill.get("recovery_authorized") is not False
                or not _seconds(bill.get("charged_seconds")) or not _seconds(bill.get("remaining_seconds"))
                or bill["remaining_seconds"] > limit):
            raise ValueError("training verification lacks a bound source budget")
        return bill["remaining_seconds"]
    if run.get("attempt") != 1:
        raise ValueError("training verification source has no protected cumulative bill")
    context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(
        source["order"], Path(jobs_root) / run["job_id"], run["job_id"])["context"]
    request = NodeExecutionRequest(f"{run['job_id']}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    inspect = inspect_multi_tpe_stopped if _multi else inspect_tpe_stopped
    return max(0., limit - inspect(request, source["order"])["elapsed_seconds_upper_bound"])


def _settle_failure(repository, request, order, root, owner, stage):
    run = repository.get_run(root.name)
    phase = run.get(FIELD, {}).get("phase")
    if stage in {"verification", "preparation"}:
        initial = owner.baseline["authorities"][-1]["run"]
        unclaimed = run.get(FIELD) == initial.get(FIELD) and (FIELD in run) == (FIELD in initial)
        committed = phase == ("reserved" if stage == "verification" else "prepared")
        mode = ("unclaimed" if unclaimed else "committed_unconfirmed" if committed else
                "failed" if phase == stage + "_failed" else "interrupted")
        return settle_retry_preparation_failure(repository, request, order, owner.baseline, stage=stage, mode=mode)
    return settle_retry_supervision(repository, request, order, owner.prepared,
        preclaim=phase == "prepared", interrupted=phase == "executing" and not os.path.lexists(root / "tpe/retry-terminal.json"),
        uncommitted=phase == "executing" and os.path.lexists(root / "tpe/retry-terminal.json"))


def execute_training_retry(repository, jobs_root, run_id, *, cancellation_token=None):
    """Verify, import and train once, returning only the supervised trial bill.

    No files or worker return value replace proof. The caller owns admission and
    outer lifecycle; an observed stop is accounted even after cancellation.
    """
    if os.name != "nt" and not sys.platform.startswith("linux"):
        raise ValueError("training dispatch requires owned Windows or Linux supervision")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_training_dispatch_entry")
    before, _, root, compiled = _retry(repository, jobs_root, run_id)
    if any(key.startswith("tpe_") for key in before["run"]) or any(
        path.name.startswith("tpe") for path in root.iterdir()
    ):
        raise ValueError("training dispatch cannot relaunch an existing attempt")
    context, order = compiled["context"], before["order"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stage = "verification"
    owner = TPERetryPreparationStopRecorder(repository, request, order, stage=stage)
    seconds = _verification_seconds(owner.baseline["authorities"][-2], jobs_root, compiled["timeout_seconds"])
    try:
        _execute(request, _verification_worker, owner, seconds, cancellation_token)
        entry, _ = seal_retry_verification_success(repository, request, order, owner.baseline)
        stage, owner = "preparation", None
        owner = TPERetryPreparationStopRecorder(repository, request, order, stage=stage)
        _execute(request, _preparation_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        entry, _ = seal_retry_import_success(repository, request, order, owner.baseline)
        stage, owner = "training", None
        owner = TPERetryStopRecorder(repository, request, order, entry["result"])
        _execute(request, _training_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        bill, _ = settle_retry_supervision(repository, request, order, owner.prepared)
        if bill.get("phase") != "trials_completed":
            raise ValueError("training dispatch did not produce completed trials")
    except Exception as error:
        if owner is not None and owner.recorded:
            try:
                _settle_failure(repository, request, order, root, owner, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_training_dispatch_complete")
    return {"training_settlement": bill, "delivery_performed": False, "run_closed": False}


def execute_training_retry_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Run a fresh training retry through settled local publication, never close it.

    This is a single invocation, not a continuation API for a used Run. A stopped
    or canceled attempt stays consumed and needs the separately admitted retry
    path. Publication and outer success remain different responsibilities.
    """
    execute_training_retry(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    before, _, root, compiled = _retry(repository, jobs_root, run_id)
    order, context = before["order"], compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if sys.platform.startswith("linux"):
        from dsnnml.service.tpe_selection_supervision import execute_owned_selection

        reserved, budget = execute_owned_selection(repository, request, order, cancellation_token=cancellation_token)
    else:
        reserved = reserve_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        budget = reserved
    stage = "export"
    owner = TPEExportStopRecorder(repository, request, order, reserved)
    try:
        _execute(request, _export_worker, owner, budget["remaining_seconds"], cancellation_token)
        bill, _ = settle_export_supervision(repository, request, order)
        stage, owner = "publication", None
        owner = TPEPublicationStopRecorder(repository, request, order, bill)
        _execute(request, _publication_worker, owner, bill["remaining_seconds"], cancellation_token)
        settle_publication_supervision(repository, request, order)
    except Exception as error:
        if owner is not None and owner.recorded:
            try:
                _settle_delivery_failure(repository, request, order, root, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    return load_published_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
