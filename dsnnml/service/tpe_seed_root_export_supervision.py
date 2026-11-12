"""Owned root export with bound startup and actual stop; not publication."""

import copy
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
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_export_supervision import (
    SeededExportStopRecorder,
    export_binding,
    inspect_seeded_export_stopped,
)
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD, execute_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import _registered_root


class _RootExportOwner(SeededExportStopRecorder):
    """Reuse immutable export hooks; bind a real root instead of retry lineage."""
    def __init__(self, repository, request, order, reserved, deadline):
        self.repository, self.deadline = repository, deadline
        self.request, self.order, self.reserved = copy.deepcopy((request, order, reserved))
        self.root, self.binding = export_binding(request, order, reserved)
        record = copy.deepcopy(repository.get_run_with_order(self.root.name))
        if record["order"] != order or record["run"].get(ROOT_DELIVERY_FIELD) != reserved:
            raise ValueError("root export reservation differs from actual Run")
        frozen = {**record, "run": {k: v for k, v in record["run"].items() if k != ROOT_DELIVERY_FIELD}}
        reader = _FrozenCompletionReader(repository, [record], [frozen], deadline)
        _registered_root(reader, self.root.parent, self.root.name)
        self.authorities = [record]
        self.armed = self.recorded = False

    def arm(self):
        self.deadline.raise_if_requested("root_export_owned_start")
        if os.path.lexists(self.root / "seeded-tpe-root-export-duration.json"):
            raise ValueError("root export duration already consumed")
        super().arm()

    def record(self, stopped):
        super().record(stopped)
        _publish(self.root / "seeded-tpe-root-export-duration.json",
            dict(binding=self.binding, elapsed_seconds_upper_bound=self.deadline.elapsed(), publication_authorized=False))


def inspect_root_export_stopped(request, order, reserved):
    root, binding = export_binding(request, order, reserved)
    stopped = inspect_seeded_export_stopped(request, order, reserved)
    path = root / "seeded-tpe-root-export-duration.json"
    raw = _read(path)
    value = _decode(raw)
    if (not isinstance(value, dict) or set(value) != {"binding", "elapsed_seconds_upper_bound", "publication_authorized"}
            or value["binding"] != binding or value["publication_authorized"] is not False
            or not _seconds(value["elapsed_seconds_upper_bound"])
            or value["elapsed_seconds_upper_bound"] < stopped["elapsed_seconds_upper_bound"]
            or _read(path) != raw or inspect_seeded_export_stopped(request, order, reserved) != stopped):
        raise ValueError("root export total elapsed evidence differs from owned stop")
    return {**stopped, "process_elapsed_seconds_upper_bound": stopped["elapsed_seconds_upper_bound"],
            "elapsed_seconds_upper_bound": value["elapsed_seconds_upper_bound"]}


def _root_export_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("root export worker requires owner deadline transport")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    reserved = record["run"].get(ROOT_DELIVERY_FIELD)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = export_binding(request, record["order"], reserved)
    if (_decode(_read(root / "seeded-tpe-export-reserved.json")) != reserved
            or _decode(_read(root / "seeded-tpe-export-start.json")) != binding):
        raise ValueError("root export worker lacks matching owned startup")
    result = execute_seeded_root_delivery(repository, root.parent, root.name, cancellation_token=token)
    return NodeExecutionResult(outputs=result)


def execute_owned_root_export(repository, jobs_root, run_id, *, cancellation_token=None):
    from dsnnml.service.tpe_seed_root_export_settlement import settle_root_export

    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("root_export_owner_start")
    record = repository.get_run_with_order(run_id)
    reserved = record["run"].get(ROOT_DELIVERY_FIELD) if isinstance(record, dict) else None
    if (not isinstance(reserved, dict) or reserved.get("phase") != "reserved"
            or not _seconds(reserved.get("remaining_seconds")) or not 0 < reserved["remaining_seconds"] <= 3600):
        raise ValueError("root owned export requires unused reserved delivery")
    deadline.seconds = reserved["remaining_seconds"]
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(record["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = _RootExportOwner(repository, request, record["order"], reserved, deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _root_export_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=deadline,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_root_export_stopped = inspect_root_export_stopped(request, record["order"], reserved)
            except Exception as inspection_error:
                error.seeded_root_export_stop_error = str(inspection_error)[:1000]
            else:
                try:
                    current = repository.get_run(run_id).get(ROOT_DELIVERY_FIELD)
                    exists = os.path.lexists(root / "seeded-tpe-delivery/terminal.json")
                    mode = ("interrupted" if not exists and current in (reserved, {**reserved, "phase": "executing"})
                            else "uncommitted" if exists and current == {**reserved, "phase": "executing"} else "committed")
                    error.seeded_root_export_settlement = settle_root_export(repository, jobs_root, run_id, mode=mode)
                except Exception as settlement_error:
                    error.seeded_root_export_settlement_error = str(settlement_error)[:1000]
        raise
    stopped = inspect_root_export_stopped(request, record["order"], reserved)
    settlement = settle_root_export(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    return dict(result=result.outputs, stopped=stopped, reserved=reserved,
                settlement=settlement, settlement_performed=True, publication_performed=False)
