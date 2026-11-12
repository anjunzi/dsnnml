"""Internal owned-process seeded retry training; no external admission/export."""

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
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_retry_execution import execute_seeded_retry
from dsnnml.service.tpe_seed_retry_supervision import (
    SeededRetryStopRecorder,
    _bound,
    inspect_seeded_retry_stopped,
)
from dsnnml.service.tpe_seed_settlement import settle_seeded_retry


def _seeded_retry_worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    compiled = prepare_seeded_tpe_order(record["order"], root, root.name)
    if context.envelope != compiled["context"].envelope:
        raise ValueError("seeded retry worker differs from compiled request")
    prepared = record["run"].get(SEED_RETRY_FIELD)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, record["order"], prepared)
    if (_decode(_read(root / "seeded-tpe-retry-start.json")) != binding
            or _decode(_read(root / "seeded-tpe-retry-prepared.json")) != prepared):
        raise ValueError("seeded retry worker has no matching owned startup")
    result = execute_seeded_retry(repository, root.parent, prepared["source_run_id"], root.name,
                                  cancellation_token=context.cancellation_token)
    return NodeExecutionResult(outputs={key: result[key] for key in
        ("phase", "reserved_epochs", "execution_elapsed_seconds", "remaining_seconds", "delivery_performed")})


def execute_owned_seeded_retry(repository, jobs_root, child_id, *, cancellation_token=None):
    """Spawn once, settle committed outcomes; preserve ambiguous failures."""
    from pathlib import Path

    record = repository.get_run_with_order(child_id)
    root = Path(jobs_root).absolute() / child_id
    compiled = prepare_seeded_tpe_order(record["order"], root, child_id)
    context = compiled["context"]
    prepared = record["run"].get(SEED_RETRY_FIELD)
    request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = SeededRetryStopRecorder(repository, request, record["order"], prepared)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _seeded_retry_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=prepared["remaining_seconds"],
            require_parent_death_containment=True).execute(registry, request, cancellation_token=cancellation_token,
                before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                current = repository.get_run(child_id).get(SEED_RETRY_FIELD)
                interrupted = current in (prepared, {**prepared, "phase": "executing"})
                error.seeded_supervised_settlement = settle_seeded_retry(repository, request, record["order"], prepared,
                                                                         interrupted=interrupted)
            except Exception as settlement_error:
                error.seeded_supervision_settlement_error = str(settlement_error)[:1000]
        raise
    stopped = inspect_seeded_retry_stopped(request, record["order"], prepared)
    settlement = settle_seeded_retry(repository, request, record["order"], prepared,
                                      cancellation_token=cancellation_token)
    return dict(result=result.outputs, stopped=stopped, prepared=prepared,
                settlement=settlement, recovery_authorized=False, settlement_performed=True)
