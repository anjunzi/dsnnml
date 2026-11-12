"""Internal vector delivery-only recovery for an already registered retry.

This module never trains, registers retries, relaunches claims, or closes Runs.
Observed process exits and independent success seals account for every stage.
"""

import copy
import os
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_delivery_preparation_supervision import (
    MultiTPEDeliveryPreparationStopRecorder,
    seal_multi_delivery_preparation_success,
    settle_multi_delivery_preparation_supervision,
)
from dsnnml.service.tpe_delivery_recovery import (
    FIELD,
    _source_bill_field,
    prepare_multi_delivery_recovery,
    reserve_multi_delivery_recovery,
)
from dsnnml.service.tpe_delivery_recovery_execution import execute_multi_delivery_recovery
from dsnnml.service.tpe_delivery_recovery_supervision import (
    MultiTPERecoveryExportStopRecorder,
    settle_multi_recovery_export_supervision,
)
from dsnnml.service.tpe_multi_root_dispatch import _settle_failure as _settle_publication_failure
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order
from dsnnml.service.tpe_publication import (
    MultiTPEPublicationStopRecorder,
    load_published_multi_tpe_delivery,
    publish_multi_tpe_delivery,
    settle_multi_publication_supervision,
)
from dsnnml.service.tpe_root_dispatch import _execute


def _retry(repository, jobs_root, child_id):
    record = copy.deepcopy(repository.get_run_with_order(child_id))
    run = record.get("run", {}) if isinstance(record, dict) else {}
    if (run.get("job_id") != child_id or run.get("status") != "running" or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != MULTI_CONTRACT or not run.get("source_job_id")):
        raise ValueError("delivery dispatch requires a running registered CPU retry")
    records = capture_delivery_authorities(repository, record, _contract=MULTI_CONTRACT)
    if len(records) < 2:
        raise ValueError("delivery dispatch requires a direct failed source")
    root = Path(jobs_root).absolute() / child_id
    if root.resolve(strict=True) != root or _decode(_read(root / "order.json")) != record["order"]:
        raise ValueError("delivery dispatch workspace or frozen order differs")
    return record, records[-2], root, prepare_multi_tpe_order(record["order"], root, child_id)


def _worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record, source, root, compiled = _retry(repository, root.parent, root.name)
    if context.envelope.to_dict() != compiled["context"].envelope.to_dict():
        raise ValueError("delivery worker request differs from immutable order")
    return repository, root, source["run"]["job_id"]


def _verification_worker(context):
    repository, root, source_id = _worker(context)
    return NodeExecutionResult(outputs=reserve_multi_delivery_recovery(repository, root.parent, source_id, root.name,
                                                               cancellation_token=context.cancellation_token))


def _preparation_worker(context):
    repository, root, source_id = _worker(context)
    return NodeExecutionResult(outputs=prepare_multi_delivery_recovery(repository, root.parent, source_id, root.name,
                                                               cancellation_token=context.cancellation_token))


def _export_worker(context):
    repository, root, source_id = _worker(context)
    result = execute_multi_delivery_recovery(repository, root.parent, source_id, root.name,
                                      cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _publication_worker(context):
    repository, root, _ = _worker(context)
    return publish_multi_tpe_delivery(repository, root.parent, root.name, cancellation_token=context.cancellation_token)


def _settle_failure(repository, request, order, root, owner, stage):
    phase = repository.get_run(root.name).get(FIELD, {}).get("phase")
    if stage in {"verification", "preparation"}:
        mode = "failed" if phase == stage + "_failed" else "interrupted"
        return settle_multi_delivery_preparation_supervision(repository, request, order, owner.baseline,
                                                       stage=stage, mode=mode)
    if stage == "export":
        mode = "complete"
        if phase == "executing":
            mode = "uncommitted" if os.path.lexists(root / "tpe-delivery-recovery/execution-terminal.json") else "interrupted"
        return settle_multi_recovery_export_supervision(repository, request, order, mode=mode)
    return _settle_publication_failure(repository, request, order, root, "publication")


def execute_multi_delivery_retry(repository, jobs_root, child_id, *, cancellation_token=None):
    """Verify, import, export and publish once; return only settled delivery.

    Caller owns retry admission and the outer lifecycle. All claimed work stays
    consumed after errors. A verified stop is accounted even when cancellation
    was requested; cancellation is checked before every next process launch.
    """
    if os.name != "nt":
        raise ValueError("delivery dispatch requires Windows owned process supervision")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_delivery_dispatch_entry")
    before, _, root, compiled = _retry(repository, jobs_root, child_id)
    if (any(key.startswith("tpe_") for key in before["run"])
            or any(os.path.lexists(root / name) for name in (
                "tpe", "tpe-delivery-recovery", "tpe-delivery-verification-start.json",
                "tpe-delivery-verification-baseline.json", "tpe-completion"))):
        raise ValueError("delivery dispatch cannot relaunch an existing attempt")
    order = before["order"]
    context = compiled["context"]
    request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stage = "verification"
    owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    pinned_source = owner.baseline["authorities"][-2]["run"]
    budget = pinned_source[_source_bill_field(pinned_source)]
    try:
        _execute(request, _verification_worker, owner, budget["remaining_seconds"], cancellation_token)
        entry, _ = seal_multi_delivery_preparation_success(repository, request, order, owner.baseline, stage=stage)
        stage = "preparation"
        owner = None
        owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
        _execute(request, _preparation_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        entry, _ = seal_multi_delivery_preparation_success(repository, request, order, owner.baseline, stage=stage)
        stage = "export"
        owner = None
        owner = MultiTPERecoveryExportStopRecorder(repository, request, order, entry["result"])
        _execute(request, _export_worker, owner, entry["report"]["remaining_seconds"], cancellation_token)
        bill, _ = settle_multi_recovery_export_supervision(repository, request, order)
        stage = "publication"
        owner = None
        owner = MultiTPEPublicationStopRecorder(repository, request, order, bill)
        _execute(request, _publication_worker, owner, bill["remaining_seconds"], cancellation_token)
        settle_multi_publication_supervision(repository, request, order)
    except Exception as error:
        if owner is not None and owner.recorded:
            try:
                _settle_failure(repository, request, order, root, owner, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    return load_published_multi_tpe_delivery(repository, jobs_root, child_id, cancellation_token=cancellation_token)
