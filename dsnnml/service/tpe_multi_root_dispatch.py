"""Internal serial vector-root controller; no HTTP admission or Run closing.

Separate worker entry points reject scalar orders. Existing numerical executors,
owned process supervision and cumulative settlement remain authoritative.
"""

import os
from dataclasses import replace

from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_delivery_execution import execute_reserved_multi_tpe_delivery
from dsnnml.service.tpe_delivery_reservation import FIELD, reserve_multi_tpe_delivery
from dsnnml.service.tpe_export_supervision import (
    MultiTPEExportStopRecorder,
    settle_multi_export_supervision,
)
from dsnnml.service.tpe_publication import (
    MultiTPEPublicationStopRecorder,
    load_published_multi_tpe_delivery,
    publish_multi_tpe_delivery,
    settle_multi_publication_supervision,
)
from dsnnml.service.tpe_root_dispatch import _execute, _root
from dsnnml.service.tpe_supervision import (
    MultiTPERegisteredRootStopRecorder,
    inspect_multi_tpe_stopped,
)


def _worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    _, root, compiled = _root(repository, root.parent, root.name, _multi=True)
    if context.envelope.to_dict() != compiled["context"].envelope.to_dict():
        raise ValueError("multi-objective worker differs from immutable root order")
    return repository, root, compiled


def _search_worker(context):
    _, _, compiled = _worker(context)
    result = execute_tpe_cnn_trials(replace(compiled["context"], cancellation_token=context.cancellation_token),
        compiled["spec"], timeout_seconds=compiled["timeout_seconds"], max_reserved_epochs=compiled["max_reserved_epochs"])
    return NodeExecutionResult(outputs=result["terminal"])


def _export_worker(context):
    repository, root, _ = _worker(context)
    result = execute_reserved_multi_tpe_delivery(repository, root.parent, root.name,
                                                 cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _publication_worker(context):
    repository, root, _ = _worker(context)
    return publish_multi_tpe_delivery(repository, root.parent, root.name,
                                      cancellation_token=context.cancellation_token)


def _settle_failure(repository, request, order, root, stage):
    run = repository.get_run(root.name)
    if stage == "export":
        if run.get(FIELD, {}).get("phase") == "executing":
            uncertain = os.path.lexists(root / "tpe-delivery/terminal.json")
            return settle_multi_export_supervision(repository, request, order,
                                                   interrupted=not uncertain, uncommitted=uncertain)
        return settle_multi_export_supervision(repository, request, order)
    phase = run.get("tpe_publication", {}).get("phase")
    mode = (("uncommitted" if os.path.lexists(root / "tpe-publication.json") else "interrupted")
            if phase == "publishing" else phase if phase in {"published", "canceled"} else "failed")
    return settle_multi_publication_supervision(repository, request, order, mode=mode)


def execute_multi_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Publish one fresh registered root; the lifecycle owner must close it.

    Only independently observed stops are settled. Never relaunch used state,
    refund consumed time, or infer success from a worker return alone.
    """
    if os.name != "nt":
        raise ValueError("multi-objective dispatch requires Windows owned process supervision")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_root_entry")
    before, root, compiled = _root(repository, jobs_root, run_id, _multi=True)
    if (any(key.startswith("tpe_") for key in before["run"])
            or os.path.lexists(root / "tpe") or os.path.lexists(root / "tpe-supervision-start.json")):
        raise ValueError("multi-objective root dispatch cannot relaunch an existing attempt")
    order, context = before["order"], compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    search_owner = MultiTPERegisteredRootStopRecorder(repository, request, order)
    _execute(request, _search_worker, search_owner, compiled["timeout_seconds"], cancellation_token)
    stopped = inspect_multi_tpe_stopped(request, order)
    if stopped["elapsed_seconds_upper_bound"] >= compiled["timeout_seconds"]:
        # No selection claim when the owned training stop already consumed all
        # time. The lifecycle must independently prove completion and exhaustion.
        raise TimeoutError("completed vector training exhausted cumulative time before delivery")
    reserved = reserve_multi_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    owner = MultiTPEExportStopRecorder(repository, request, order, reserved)
    stage = "export"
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
                _settle_failure(repository, request, order, root, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    return load_published_multi_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
