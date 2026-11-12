"""Owned root publication with immutable startup and actual stop evidence."""

import copy
import hashlib
import os
from pathlib import Path

from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionRequest, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_publication import _targets
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from dsnnml.service.tpe_seed_root_publication import (
    ROOT_PUBLICATION_FIELD,
    publish_seeded_root_delivery,
)
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def root_publication_binding(request, order, bill):
    root, binding = _binding(request, order, seeded=True)
    if (not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-root-export-settlement-v1"
            or bill.get("phase") != "exported" or bill.get("terminal_phase") != "exported"
            or bill.get("run_id") != root.name or bill.get("settlement_performed") is not True
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("root publication supervision requires committed export")
    return root, {**binding, "version": "seeded-tpe-root-publication-supervision-v1",
                  "source_bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest()}


class _RootPublicationOwner:
    def __init__(self, repository, request, record, deadline):
        self.repository, self.deadline = repository, deadline
        self.request, self.record_before = copy.deepcopy((request, record))
        self.bill = self.record_before["run"][ROOT_EXPORT_SETTLEMENT_FIELD]
        self.root, self.binding = root_publication_binding(request, record["order"], self.bill)
        self.armed = self.recorded = False

    def arm(self):
        self.deadline.raise_if_requested("root_publication_owned_start")
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, [self.record_before])
            paths = [*_targets(self.root).values(), self.root / "card.json",
                     self.root / "seeded-tpe-root-publication.json"]
            paths.extend(self.root / ("seeded-tpe-root-publication-" + name + ".json")
                         for name in ("source", "start", "exit"))
            if (self.armed or self.recorded or ROOT_PUBLICATION_FIELD in self.record_before["run"]
                    or any(os.path.lexists(path) or path.resolve() != path for path in paths)):
                raise ValueError("root publication start consumed, redirected or target exists")
            _publish(self.root / "seeded-tpe-root-publication-source.json", self.bill)
            _publish(self.root / "seeded-tpe-root-publication-start.json", self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("root publication stop requires armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        if (_bytes(_decode(_read(self.root / "seeded-tpe-root-publication-source.json"))) != _bytes(self.bill)
                or _decode(_read(self.root / "seeded-tpe-root-publication-start.json")) != self.binding):
            raise ValueError("root publication startup changed")
        _publish(self.root / "seeded-tpe-root-publication-exit.json",
                 dict(binding=self.binding, stopped=stopped, elapsed_seconds_upper_bound=self.deadline.elapsed(),
                      run_success_authorized=False))
        self.recorded = True


def inspect_root_publication_stopped(request, order, bill):
    root, binding = root_publication_binding(request, order, bill)
    paths = [root / ("seeded-tpe-root-publication-" + name + ".json") for name in ("source", "start", "exit")]
    raws = [_read(path) for path in paths]
    source, start, receipt = [_decode(raw) for raw in raws]
    if (_bytes(source) != _bytes(bill) or start != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["run_success_authorized"] is not False):
        raise ValueError("root publication stop differs from source")
    _validate_stop(receipt["stopped"])
    upper = receipt["elapsed_seconds_upper_bound"]
    if (not _seconds(upper) or upper < receipt["stopped"]["elapsed_seconds"]
            or [_read(path) for path in paths] != raws):
        raise ValueError("root publication total elapsed or evidence changed")
    return dict(tree_exit_status="observed_empty_owned_job", source_bill_sha256=binding["source_bill_sha256"],
                receipt_sha256=hashlib.sha256(raws[-1]).hexdigest(), elapsed_seconds_upper_bound=upper,
                process_elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
                exitcode=receipt["stopped"]["tree"]["exitcode"], timed_out=receipt["stopped"]["timed_out"],
                run_success_authorized=False)


def _root_publication_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("root publication worker requires owner deadline")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    record = repository.get_run_with_order(root.name)
    bill = record["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = root_publication_binding(request, record["order"], bill)
    if (_bytes(_decode(_read(root / "seeded-tpe-root-publication-source.json"))) != _bytes(bill)
            or _decode(_read(root / "seeded-tpe-root-publication-start.json")) != binding):
        raise ValueError("root publication worker lacks matching owned start")
    return publish_seeded_root_delivery(repository, root.parent, root.name, cancellation_token=token)


def execute_owned_root_publication(repository, jobs_root, run_id, *, cancellation_token=None):
    from dsnnml.service.tpe_seed_root_publication_settlement import settle_root_publication

    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("root_publication_owner_start")
    record = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(record, dict) or ROOT_PUBLICATION_FIELD in record["run"]:
        raise ValueError("root owned publication requires unconsumed Run")
    bill = record["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(record["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    root_publication_binding(request, record["order"], bill)
    deadline.seconds = bill["remaining_seconds"]
    if _bytes(settle_root_export(repository, jobs_root, run_id, cancellation_token=deadline, read_only=True)) != _bytes(bill):
        raise ValueError("root publication source changed before dispatch")
    owner = _RootPublicationOwner(repository, request, record, deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _root_publication_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=deadline,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_root_publication_stopped = inspect_root_publication_stopped(request, record["order"], bill)
            except Exception as inspection_error:
                error.seeded_root_publication_stop_error = str(inspection_error)[:1000]
            else:
                try:
                    error.seeded_root_publication_settlement = settle_root_publication(repository, jobs_root, run_id)
                except Exception as settlement_error:
                    error.seeded_root_publication_settlement_error = str(settlement_error)[:1000]
        raise
    settled = settle_root_publication(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    return dict(result=result, stopped=inspect_root_publication_stopped(request, record["order"], bill),
                settlement=settled, settlement_performed=True, run_success_authorized=False)
