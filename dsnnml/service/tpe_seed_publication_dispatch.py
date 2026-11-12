"""Owned internal publication worker; successful return is not Run admission."""

import os
from pathlib import Path

from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionRequest, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_publication import publish_seeded_delivery
from dsnnml.service.tpe_seed_publication_settlement import settle_seeded_publication
from dsnnml.service.tpe_seed_publication_supervision import (
    SeededPublicationStopRecorder,
    inspect_seeded_publication_stopped,
    publication_binding,
)
from dsnnml.service.tpe_seed_settlement import EXPORT_SETTLEMENT_FIELD, PUBLICATION_FIELD


def _seeded_publication_worker(context):
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    compiled = prepare_seeded_tpe_order(record["order"], root, root.name)
    if context.envelope != compiled["context"].envelope:
        raise ValueError("seeded publication worker differs from compiled request")
    bill = record["run"].get(EXPORT_SETTLEMENT_FIELD)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = publication_binding(request, record["order"], bill)
    if (_decode(_read(root / "seeded-tpe-publication-source.json")) != bill
            or _decode(_read(root / "seeded-tpe-publication-start.json")) != binding):
        raise ValueError("seeded publication worker lacks matching owned start")
    return publish_seeded_delivery(repository, root.parent, root.name, cancellation_token=context.cancellation_token)


def execute_owned_seeded_publication(repository, jobs_root, run_id, *, cancellation_token=None):
    record = repository.get_run_with_order(run_id)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(record["order"], root, run_id)["context"]
    bill = record["run"].get(EXPORT_SETTLEMENT_FIELD)
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = SeededPublicationStopRecorder(repository, request, record["order"], bill)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _seeded_publication_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=bill["remaining_seconds"],
            require_parent_death_containment=True).execute(registry, request, cancellation_token=cancellation_token,
                before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                state = repository.get_run(run_id)
                publication = state.get(PUBLICATION_FIELD)
                if PUBLICATION_FIELD not in state:
                    mode = "preclaim_stopped"
                elif isinstance(publication, dict) and publication.get("phase") == "publishing":
                    mode = "uncommitted" if os.path.lexists(root / "seeded-tpe-publication.json") else "interrupted"
                else:
                    mode = publication.get("phase") if isinstance(publication, dict) else None
                error.seeded_publication_settlement = settle_seeded_publication(repository, request, record["order"], bill, mode=mode)
            except Exception as settlement_error:
                error.seeded_publication_settlement_error = str(settlement_error)[:1000]
        raise
    settled = settle_seeded_publication(repository, request, record["order"], bill, cancellation_token=cancellation_token)
    return dict(result=result, stopped=inspect_seeded_publication_stopped(request, record["order"], bill),
                settlement=settled, settlement_performed=True, run_success_authorized=False)
