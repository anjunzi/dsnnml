"""One-shot owned vector training recovery; no admission or Run closure.

Preparation, training and delivery use independent owners and cumulative bills.
The shared scalar preflight helpers require an explicit vector contract here.
"""

import os

from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.tpe_delivery_execution import execute_reserved_multi_tpe_delivery
from dsnnml.service.tpe_delivery_reservation import reserve_multi_tpe_delivery
from dsnnml.service.tpe_export_supervision import (
    MultiTPEExportStopRecorder,
    settle_multi_export_supervision,
)
from dsnnml.service.tpe_multi_root_dispatch import _settle_failure as _settle_delivery_failure
from dsnnml.service.tpe_publication import (
    MultiTPEPublicationStopRecorder,
    load_published_multi_tpe_delivery,
    publish_multi_tpe_delivery,
    settle_multi_publication_supervision,
)
from dsnnml.service.tpe_retry_execution import execute_prepared_multi_tpe_retry
from dsnnml.service.tpe_retry_preparation import prepare_multi_tpe_retry_dispatch
from dsnnml.service.tpe_retry_preparation_supervision import (
    MultiTPERetryPreparationStopRecorder,
    seal_multi_retry_import_success,
    seal_multi_retry_verification_success,
    settle_multi_retry_preparation_failure,
)
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry
from dsnnml.service.tpe_retry_supervision import (
    MultiTPERetryStopRecorder,
    settle_multi_retry_supervision,
)
from dsnnml.service.tpe_root_dispatch import _execute
from dsnnml.service.tpe_training_dispatch import _retry, _verification_seconds, _worker


def _verification_worker(context):
    repo, root, source = _worker(context, _multi=True)
    result = reserve_multi_tpe_retry(repo, root.parent, source, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _preparation_worker(context):
    repo, root, source = _worker(context, _multi=True)
    result = prepare_multi_tpe_retry_dispatch(repo, root.parent, source, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def _training_worker(context):
    repo, root, source = _worker(context, _multi=True)
    result = execute_prepared_multi_tpe_retry(repo, root.parent, source, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _export_worker(context):
    repo, root, _ = _worker(context, _multi=True)
    result = execute_reserved_multi_tpe_delivery(repo, root.parent, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _publication_worker(context):
    repo, root, _ = _worker(context, _multi=True)
    return publish_multi_tpe_delivery(repo, root.parent, root.name, cancellation_token=context.cancellation_token)


def _settle_failure(repository, request, order, root, owner, stage):
    run = repository.get_run(root.name)
    phase = run.get(FIELD, {}).get("phase")
    if stage in {"verification", "preparation"}:
        initial = owner.baseline["authorities"][-1]["run"]
        unclaimed = run.get(FIELD) == initial.get(FIELD) and (FIELD in run) == (FIELD in initial)
        committed = phase == ("reserved" if stage == "verification" else "prepared")
        mode = ("unclaimed" if unclaimed else "committed_unconfirmed" if committed else
                "failed" if phase == stage + "_failed" else "interrupted")
        return settle_multi_retry_preparation_failure(repository, request, order, owner.baseline, stage=stage, mode=mode)
    return settle_multi_retry_supervision(repository, request, order, owner.prepared,
        preclaim=phase == "prepared", interrupted=phase == "executing" and not os.path.lexists(root / "tpe/retry-terminal.json"),
        uncommitted=phase == "executing" and os.path.lexists(root / "tpe/retry-terminal.json"))


def execute_multi_training_retry(repository, jobs_root, run_id, *, cancellation_token=None):
    """Verify, import and resume once; caller owns registration and lifecycle.

    Never use a worker return as proof or reissue a consumed stage. Independent
    owner evidence is settled even when execution ended through cancellation.
    """
    if os.name != "nt":
        raise ValueError("vector training dispatch requires Windows owned process supervision")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_training_dispatch_entry")
    before, _, root, compiled = _retry(repository, jobs_root, run_id, _multi=True)
    if any(key.startswith("tpe_") for key in before["run"]) or any(path.name.startswith("tpe") for path in root.iterdir()):
        raise ValueError("vector training dispatch cannot relaunch an existing attempt")
    order, context = before["order"], compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stage = "verification"
    owner = MultiTPERetryPreparationStopRecorder(repository, request, order, stage=stage)
    seconds = _verification_seconds(owner.baseline["authorities"][-2], jobs_root, compiled["timeout_seconds"], _multi=True)
    try:
        _execute(request, _verification_worker, owner, seconds, cancellation_token)
        entry, _ = seal_multi_retry_verification_success(repository, request, order, owner.baseline)
        stage, owner = "preparation", None
        owner = MultiTPERetryPreparationStopRecorder(repository, request, order, stage=stage)
        _execute(request, _preparation_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        entry, _ = seal_multi_retry_import_success(repository, request, order, owner.baseline)
        stage, owner = "training", None
        owner = MultiTPERetryStopRecorder(repository, request, order, entry["result"])
        _execute(request, _training_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        bill, _ = settle_multi_retry_supervision(repository, request, order, owner.prepared)
        if bill.get("phase") != "trials_completed":
            raise ValueError("vector training dispatch did not complete its trials")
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


def execute_multi_training_retry_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Run one fresh vector training retry through settled local publication.

    This is not a continuation entry for an already consumed Run. A failure
    leaves its evidence intact; recovery requires a separately admitted Run.
    """
    trained = execute_multi_training_retry(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    if trained["training_settlement"]["remaining_seconds"] <= 0:
        raise TimeoutError("completed vector retry exhausted cumulative time before delivery")
    before, _, root, compiled = _retry(repository, jobs_root, run_id, _multi=True)
    order, context = before["order"], compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    reserved = reserve_multi_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    stage = "export"
    owner = MultiTPEExportStopRecorder(repository, request, order, reserved)
    try:
        _execute(request, _export_worker, owner, reserved["remaining_seconds"], cancellation_token)
        bill, _ = settle_multi_export_supervision(repository, request, order)
        stage, owner = "publication", None
        owner = MultiTPEPublicationStopRecorder(repository, request, order, bill)
        _execute(request, _publication_worker, owner, bill["remaining_seconds"], cancellation_token)
        settle_multi_publication_supervision(repository, request, order)
    except Exception as error:
        if owner is not None and owner.recorded:
            try:
                _settle_delivery_failure(repository, request, order, root, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    return load_published_multi_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
