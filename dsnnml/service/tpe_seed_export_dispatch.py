"""Internal fixed-seed export in a contained worker; no publication or close."""

import os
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
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_delivery_execution import execute_seeded_delivery
from dsnnml.service.tpe_seed_export_settlement import (
    settle_seeded_export,
    settle_seeded_export_interrupted,
)
from dsnnml.service.tpe_seed_export_supervision import (
    SeededExportStopRecorder,
    export_binding,
    inspect_seeded_export_stopped,
)
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD


def _seeded_export_worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    compiled = prepare_seeded_tpe_order(record["order"], root, root.name)
    if context.envelope != compiled["context"].envelope:
        raise ValueError("seeded export worker differs from compiled request")
    reserved = record["run"].get(DELIVERY_FIELD)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = export_binding(request, record["order"], reserved)
    if (_decode(_read(root / "seeded-tpe-export-reserved.json")) != reserved
            or _decode(_read(root / "seeded-tpe-export-start.json")) != binding):
        raise ValueError("seeded export worker lacks matching owned start")
    result = execute_seeded_delivery(repository, root.parent, root.name, cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs=result)


def execute_owned_seeded_export(repository, jobs_root, run_id, *, cancellation_token=None):
    record = repository.get_run_with_order(run_id)
    root = Path(jobs_root).absolute() / run_id
    compiled = prepare_seeded_tpe_order(record["order"], root, run_id)
    context, reserved = compiled["context"], record["run"].get(DELIVERY_FIELD)
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = SeededExportStopRecorder(repository, request, record["order"], reserved)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _seeded_export_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=reserved["remaining_seconds"],
            require_parent_death_containment=True).execute(registry, request, cancellation_token=cancellation_token,
                before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                current = repository.get_run(run_id).get(DELIVERY_FIELD)
                terminal_exists = os.path.lexists(root / "seeded-tpe-delivery/terminal.json")
                if current in (reserved, {**reserved, "phase": "executing"}) and not terminal_exists:
                    report = settle_seeded_export_interrupted(repository, request, record["order"], reserved)
                else:
                    report = settle_seeded_export(repository, request, record["order"], reserved,
                        uncommitted=current == {**reserved, "phase": "executing"} and terminal_exists)
                error.seeded_export_settlement = report
            except Exception as settlement_error:
                error.seeded_export_settlement_error = str(settlement_error)[:1000]
        raise
    settlement = settle_seeded_export(repository, request, record["order"], reserved,
                                      cancellation_token=cancellation_token)
    return dict(result=result.outputs, stopped=inspect_seeded_export_stopped(request, record["order"], reserved),
                reserved=reserved, settlement=settlement, settlement_performed=True, publication_performed=False)
