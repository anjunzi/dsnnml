"""Owned finalization: immutable stop accounting without rewriting completed Runs."""

import copy
import logging
import os
import re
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
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_completion import _digest
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_finalization import (
    ROOT_COMPLETION_FIELD,
    ROOT_FINALIZATION_FIELD,
    finalize_verified_root_run,
    load_completed_root_run,
)
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _paths(root):
    return [root / ("seeded-tpe-root-finalization-" + name + ".json") for name in ("source", "start", "exit")]


def _recovered_path(root):
    return root / "seeded-tpe-root-finalization-exit-recovered.json"


def _evidence_paths(root):
    source, start, primary = _paths(root)
    recovered = _recovered_path(root)
    present = [p for p in (primary, recovered) if os.path.lexists(p)]
    if len(present) != 1:
        raise ValueError("root finalization requires exactly one stop receipt")
    return [source, start, present[0]]


def _persist_observed_stop(path, receipt, *, publisher=None):
    # Only called while the original owner still holds its actual stop callback.
    # A write that raised after publishing is acknowledged, never overwritten.
    try:
        (_publish if publisher is None else publisher)(path, receipt)
    except OSError:
        if not os.path.lexists(path) or _read(path) != _bytes(receipt):
            raise
        logging.getLogger(__name__).warning("Acknowledged matching observed stop after write error")


def _bound(request, record):
    root, binding = _binding(request, record["order"], seeded=True)
    run = record["run"]
    bill = run.get(ROOT_VERIFICATION_FIELD)
    if (run.get("job_id") != root.name or run.get("root_job_id") != root.name or run.get("source_job_id")
            or type(run.get("attempt")) is not int or run["attempt"] != 1 or run.get("status") != "running"
            or ROOT_COMPLETION_FIELD in run or ROOT_FINALIZATION_FIELD in run
            or not isinstance(bill, dict) or bill.get("phase") != "verified"
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("root finalization supervision requires committed verified unconsumed root")
    return root, {**binding, "version": "seeded-tpe-root-finalization-supervision-v1",
                  "authority_sha256": _digest(record), "source_bill_sha256": _digest(bill)}


class _FinalizationOwner:
    def __init__(self, repository, request, record, deadline):
        self.repository, self.deadline = repository, deadline
        self.request, self.before = copy.deepcopy((request, record))
        self.root, self.binding = _bound(request, record)
        self.armed = self.recorded = False

    def arm(self):
        self.deadline.raise_if_requested("root_finalization_owned_start")
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, [self.before])
            paths = _paths(self.root)
            if (self.armed or self.recorded or any(os.path.lexists(p) or p.resolve() != p for p in
                    paths + [_recovered_path(self.root), self.root / "seeded-tpe-root-completion"])):
                raise ValueError("root finalization supervision already consumed or redirected")
            _publish(paths[0], self.before)
            _publish(paths[1], self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("root finalization stop requires armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        source, start, target = _paths(self.root)
        if _read(source) != _bytes(self.before) or _decode(_read(start)) != self.binding:
            raise ValueError("root finalization startup changed")
        receipt = dict(binding=self.binding, stopped=stopped,
                       elapsed_seconds_upper_bound=self.deadline.elapsed(), run_success_authorized=False)
        try:
            _persist_observed_stop(target, receipt)
        except OSError:
            recovered = _recovered_path(self.root)
            if (os.path.lexists(target) or os.path.lexists(recovered)
                    or _read(source) != _bytes(self.before) or _decode(_read(start)) != self.binding):
                raise
            # No retry of the process callback or reconstruction from disk. This
            # separate immutable path preserves the same live observed receipt.
            _persist_observed_stop(recovered, receipt)
            logging.getLogger(__name__).warning("Persisted observed finalization stop in recovery receipt")
        self.recorded = True


def inspect_root_finalization_stopped(request, record):
    """Inspect actual stop and total owner cost; never authorize Run completion."""
    root, binding = _bound(request, record)
    paths = _evidence_paths(root)
    raws = [_read(path) for path in paths]
    source, start, receipt = [_decode(raw) for raw in raws]
    if (_bytes(source) != _bytes(record) or start != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["run_success_authorized"] is not False):
        raise ValueError("root finalization stop differs from source")
    _validate_stop(receipt["stopped"])
    upper = receipt["elapsed_seconds_upper_bound"]
    if (not _seconds(upper) or upper < receipt["stopped"]["elapsed_seconds"]
            or _evidence_paths(root) != paths or [_read(path) for path in paths] != raws):
        raise ValueError("root finalization elapsed or evidence changed")
    bill = record["run"][ROOT_VERIFICATION_FIELD]
    return dict(version="seeded-tpe-root-finalization-stop-v1", run_id=root.name,
        tree_exit_status="observed_empty_owned_job", source_bill_sha256=_digest(bill),
        receipt_sha256=_digest(receipt), receipt_path=paths[-1].name,
        elapsed_seconds_upper_bound=upper,
        process_elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
        exitcode=receipt["stopped"]["tree"]["exitcode"], timed_out=receipt["stopped"]["timed_out"],
        charged_seconds=bill["charged_seconds"] + upper,
        remaining_seconds=max(0., bill["remaining_seconds"] - upper), reserved_epochs=bill["reserved_epochs"],
        time_scope="through_owned_process_stop", run_success_authorized=False)


def _root_finalization_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("root finalization worker requires owner deadline")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run_with_order(root.name)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, before)
    source, start, _ = _paths(root)
    if _read(source) != _bytes(before) or _decode(_read(start)) != binding:
        raise ValueError("root finalization worker lacks matching owned start")
    run, already = finalize_verified_root_run(repository, root.parent, root.name, cancellation_token=token)
    if already:
        raise ValueError("root finalization worker did not consume its opportunity")
    return NodeExecutionResult(outputs={"completed_run_sha256": _digest(run)})


def execute_owned_root_finalization(repository, jobs_root, run_id, *, cancellation_token=None):
    """Finalize once, or only reprove a committed result; never repair partial files.

    Stop cost includes child persistence and teardown, not subsequent observation
    or writing the stop receipt itself. It supplements, never rewrites, Run cost.
    """
    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("root_finalization_owner_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root finalization requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("root finalization Run missing")
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if ROOT_COMPLETION_FIELD in before["run"]:
        # A committed response may have been lost. Observe, do not redispatch.
        source = _decode(_read(_paths(root)[0]))
        stopped = inspect_root_finalization_stopped(request, source)
        proved = load_completed_root_run(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        if (proved["run"][ROOT_COMPLETION_FIELD]["before_run"] != source["run"]
                or before["order"] != source["order"] or proved["run"] != before["run"]):
            raise ValueError("root finalization committed source changed")
        return dict(run=proved["run"], already_completed=True, stopped=stopped)
    _bound(request, before)
    deadline.seconds = before["run"][ROOT_VERIFICATION_FIELD]["remaining_seconds"]
    owner = _FinalizationOwner(repository, request, before, deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _root_finalization_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=deadline,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_root_finalization_stopped = inspect_root_finalization_stopped(request, before)
            except Exception as inspection_error:
                error.seeded_root_finalization_stop_error = str(inspection_error)[:1000]
        raise
    stopped = inspect_root_finalization_stopped(request, before)
    proved = load_completed_root_run(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    if (result.outputs != {"completed_run_sha256": _digest(proved["run"])}
            or proved["run"][ROOT_COMPLETION_FIELD]["before_run"] != before["run"]
            or repository.get_run_with_order(run_id) != {**before, "run": proved["run"]}):
        raise ValueError("root finalization return differs from committed proof")
    return dict(run=proved["run"], already_completed=False, stopped=stopped)
