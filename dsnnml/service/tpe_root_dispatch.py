"""Internal supervised root delivery; admission, retry and Run closing stay separate.

Windows Job owners or the private Linux owned-stage adapter supply evidence.
Public Linux admission remains separately gated. This controller never
relaunches an existing attempt or promotes files/worker return values to success.
"""

import copy
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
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
from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder


def _root(repository, jobs_root, run_id, *, _multi=False):
    record = copy.deepcopy(repository.get_run_with_order(run_id))
    run = record.get("run", {}) if isinstance(record, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != "running"
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT) or run.get("device") != "cpu"
            or run.get("attempt") != 1 or run.get("source_job_id") or run.get("root_job_id") != run_id):
        raise ValueError("TPE root dispatch requires its running CPU root authority")
    capture_delivery_authorities(repository, record, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("TPE root workspace is redirected")
    if _decode(_read(root / "order.json")) != record["order"]:
        raise ValueError("TPE root order file differs from immutable authority")
    compiler = prepare_multi_tpe_order if _multi else prepare_tpe_order
    return record, root, compiler(record["order"], root, run_id)


def _worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    _, root, compiled = _root(repository, root.parent, root.name)
    if context.envelope.to_dict() != compiled["context"].envelope.to_dict():
        raise ValueError("TPE worker request differs from root order")
    return repository, root, compiled


def _search_worker(context):
    _, _, compiled = _worker(context)
    result = execute_tpe_cnn_trials(replace(compiled["context"], cancellation_token=context.cancellation_token),
        compiled["spec"], timeout_seconds=compiled["timeout_seconds"], max_reserved_epochs=compiled["max_reserved_epochs"])
    return NodeExecutionResult(outputs=result["terminal"])


def _export_worker(context):
    repository, root, _ = _worker(context)
    result = execute_reserved_tpe_delivery(repository, root.parent, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result["terminal"])


def _publication_worker(context):
    repository, root, _ = _worker(context)
    return publish_tpe_delivery(repository, root.parent, root.name, cancellation_token=context.cancellation_token)


def _execute(request, runner, owner, seconds, token):
    if token is not None:
        token.raise_if_requested("tpe_root_before_dispatch")
    if seconds <= 0:
        raise TimeoutError("TPE root stage has no remaining budget")
    deadline = time.monotonic() + seconds
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", runner))
    if sys.platform.startswith("linux"):
        from dsnnml.service.linux_tpe_binding import execute
        return execute(registry, request, owner, seconds, token)
    return NodeProcessExecutor(timeout_seconds=seconds, require_parent_death_containment=True).execute(
        registry, request, cancellation_token=token, before_process_start=owner.arm,
        on_process_stopped=owner.record, remaining_budget=lambda: max(0., deadline - time.monotonic()))


def _settle_failure(repository, request, order, root, stage):
    """Select a candidate classification; existing inspectors prove it fully."""
    run = repository.get_run(root.name)
    if stage == "export":
        # FIELD is shared with the reservation/executor, not a public parameter.
        from dsnnml.service.tpe_delivery_reservation import FIELD
        phase = run.get(FIELD, {}).get("phase")
        if phase == "executing":
            uncertain = os.path.lexists(root / "tpe-delivery/terminal.json")
            return settle_export_supervision(repository, request, order, interrupted=not uncertain, uncommitted=uncertain)
        return settle_export_supervision(repository, request, order)
    phase = run.get("tpe_publication", {}).get("phase")
    if phase == "publishing":
        mode = "uncommitted" if os.path.lexists(root / "tpe-publication.json") else "interrupted"
    else:
        mode = phase if phase in {"published", "canceled"} else "failed"
    return settle_publication_supervision(repository, request, order, mode=mode)


def execute_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Drive one fresh root through settled publication, leaving Run running.

    The caller owns admission and final lifecycle. Failure preserves the original
    exception and any settlement failure; no unknown stop is treated as settled.
    Cancellation cannot launch a later stage. Accounting after an observed stop
    is non-cancelable so a stop request cannot silently erase consumed budget.
    """
    if os.name != "nt" and not sys.platform.startswith("linux"):
        raise ValueError("TPE root dispatch requires owned Windows or Linux supervision")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_root_entry")
    before, root, compiled = _root(repository, jobs_root, run_id)
    if (any(key.startswith("tpe_") for key in before["run"])
            or os.path.lexists(root / "tpe") or os.path.lexists(root / "tpe-supervision-start.json")):
        raise ValueError("TPE root dispatch cannot relaunch an existing attempt")
    order = before["order"]
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    search_owner = TPERegisteredRootStopRecorder(repository, request, order)
    _execute(request, _search_worker, search_owner, compiled["timeout_seconds"], cancellation_token)
    if sys.platform.startswith("linux"):
        from dsnnml.service.tpe_selection_supervision import execute_owned_selection

        reserved, budget = execute_owned_selection(repository, request, order, cancellation_token=cancellation_token)
    else:
        reserved = reserve_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        budget = reserved
    owner = TPEExportStopRecorder(repository, request, order, reserved)
    stage = "export"
    try:
        _execute(request, _export_worker, owner, budget["remaining_seconds"], cancellation_token)
        bill, _ = settle_export_supervision(repository, request, order)
        stage = "publication"
        owner = None
        owner = TPEPublicationStopRecorder(repository, request, order, bill)
        _execute(request, _publication_worker, owner, bill["remaining_seconds"], cancellation_token)
        settle_publication_supervision(repository, request, order)
    except Exception as error:
        if owner is not None and owner.recorded:
            try:
                _settle_failure(repository, request, order, root, stage)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise
    return load_published_tpe_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token)
