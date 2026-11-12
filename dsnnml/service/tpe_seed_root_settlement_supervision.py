"""One owned abnormal settlement process; actual stop is not recovery authority."""

import copy
import logging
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
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_finalization import ROOT_COMPLETION_FIELD
from dsnnml.service.tpe_seed_root_finalization_inspection import inspect_root_finalization
from dsnnml.service.tpe_seed_root_finalization_settlement import (
    ROOT_FINALIZATION_SETTLEMENT_FIELD,
    _start,
    inspect_pending_root_finalization_settlement,
    load_settled_root_finalization,
    settle_root_finalization,
)
from dsnnml.service.tpe_seed_root_finalization_supervision import _persist_observed_stop
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _paths(root):
    return [root / ("seeded-tpe-root-settlement-" + name + ".json") for name in ("source", "start", "exit")]


def _recovered_path(root):
    return root / "seeded-tpe-root-settlement-exit-recovered.json"


def _evidence_paths(root):
    source, start, primary = _paths(root)
    present = [path for path in (primary, _recovered_path(root)) if os.path.lexists(path)]
    if len(present) != 1:
        raise ValueError("root settlement requires exactly one stop receipt")
    return [source, start, present[0]]


def _bound(request, record):
    root, binding = _binding(request, record["order"], seeded=True)
    run = record["run"]
    if (run.get("job_id") != root.name or run.get("root_job_id") != root.name or run.get("source_job_id")
            or type(run.get("attempt")) is not int or run["attempt"] != 1 or run.get("status") != "running"
            or ROOT_COMPLETION_FIELD in run or ROOT_FINALIZATION_SETTLEMENT_FIELD in run):
        raise ValueError("settlement supervision requires unconsumed running root")
    bill = run.get(ROOT_VERIFICATION_FIELD)
    if (not isinstance(bill, dict) or bill.get("phase") != "verified"
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("settlement supervision requires verified observation ceiling")
    return root, {**binding, "version": "seeded-tpe-root-settlement-supervision-v1",
                  "authority_sha256": _digest(record)}


def _owner_fields(root, source, owned, *, admission=False):
    """Fence both direct and supervised claimants under the same SQL lock."""
    paths = _paths(root)
    if not owned:
        if any(os.path.lexists(path) for path in paths + [_recovered_path(root)]):
            raise ValueError("direct settlement conflicts with owned supervision")
        return {}
    context = prepare_seeded_tpe_order(source["order"], root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, source)
    if (_read(paths[0]) != _bytes(source) or _read(paths[1]) != _bytes(binding)
            or (admission and any(os.path.lexists(path) for path in (paths[2], _recovered_path(root))))):
        raise ValueError("owned settlement startup differs or already stopped")
    return {"supervision_sha256": _digest(binding)}


class _SettlementOwner:
    def __init__(self, repository, request, before, deadline):
        self.repository, self.deadline = repository, deadline
        self.before = copy.deepcopy(before)
        self.root, self.binding = _bound(request, self.before)
        self.armed = self.recorded = False

    def arm(self):
        self.deadline.raise_if_requested("root_settlement_owned_start")
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, [self.before])
            paths = _paths(self.root)
            if self.armed or self.recorded or any(os.path.lexists(p) or p.resolve() != p
                                                 for p in paths + [_recovered_path(self.root)]):
                raise ValueError("root settlement supervision already consumed or redirected")
            _publish(paths[0], self.before)
            _publish(paths[1], self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("root settlement stop requires armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        source, start, target = _paths(self.root)
        if _read(source) != _bytes(self.before) or _decode(_read(start)) != self.binding:
            raise ValueError("root settlement startup changed")
        receipt = dict(binding=self.binding, stopped=stopped,
                       elapsed_seconds_upper_bound=self.deadline.elapsed(), recovery_authorized=False)
        try:
            _persist_observed_stop(target, receipt, publisher=_publish)
        except OSError:
            recovered = _recovered_path(self.root)
            if (os.path.lexists(target) or os.path.lexists(recovered)
                    or _read(source) != _bytes(self.before) or _decode(_read(start)) != self.binding):
                raise
            _persist_observed_stop(recovered, receipt, publisher=_publish)
            logging.getLogger(__name__).warning("Persisted actual settlement stop in recovery receipt")
        self.recorded = True


def inspect_root_settlement_stopped(request, source):
    """Prove only this owned process stopped, not which database writer won."""
    root, binding = _bound(request, source)
    paths = _evidence_paths(root)
    raws = [_read(path) for path in paths]
    saved, start, receipt = [_decode(raw) for raw in raws]
    if (saved != source or start != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("root settlement stopped source differs")
    _validate_stop(receipt["stopped"])
    upper = receipt["elapsed_seconds_upper_bound"]
    if (not _seconds(upper) or upper < receipt["stopped"]["elapsed_seconds"]
            or _evidence_paths(root) != paths or [_read(path) for path in paths] != raws):
        raise ValueError("root settlement duration or evidence changed")
    return dict(version="seeded-tpe-root-settlement-stop-v1", run_id=root.name,
                source_authority_sha256=_digest(source), receipt_sha256=_digest(receipt), receipt_path=paths[-1].name,
                tree_exit_status="observed_empty_owned_job", elapsed_seconds_upper_bound=upper,
                process_elapsed_seconds_upper_bound=receipt["stopped"]["elapsed_seconds"],
                exitcode=receipt["stopped"]["tree"]["exitcode"], timed_out=receipt["stopped"]["timed_out"],
                time_scope="through_owned_settlement_process_stop", recovery_authorized=False,
                run_success_authorized=False)


def inspect_preclaim_root_settlement_stopped(repository, jobs_root, run_id, *, cancellation_token=None):
    """Prove actual preclaim stop and unchanged source, never infer from absence."""
    token, current = _start(repository, run_id, cancellation_token)
    if ROOT_FINALIZATION_SETTLEMENT_FIELD in current["run"]:
        raise ValueError("preclaim settlement inspection requires no consumed claim")
    _limit_deadline(token, current["run"], bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    fields = _owner_fields(root, current, True)
    context = prepare_seeded_tpe_order(current["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_settlement_stopped(request, current)
    reader = _FrozenCompletionReader(repository, [current], [current], token)
    observed = inspect_root_finalization(reader, jobs_root, run_id, cancellation_token=token)
    if observed["completion_committed"] or observed["phase"] not in {
            "preclaim_stopped", "finalization_interrupted", "failed", "canceled"}:
        raise ValueError("preclaim settlement requires stopped abnormal finalization")
    if (_owner_fields(root, current, True) != fields
            or inspect_root_settlement_stopped(request, current) != stopped):
        raise ValueError("preclaim root settlement evidence changed")
    reader.get_run_with_order(run_id)
    token.raise_if_requested("preclaim_root_settlement_inspection_return")
    return dict(version="seeded-tpe-root-preclaim-settlement-stop-v1", run_id=run_id, phase="preclaim_stopped",
                authority_sha256=_digest(current), supervision_sha256=fields["supervision_sha256"],
                observation=copy.deepcopy(observed), stopped=copy.deepcopy(stopped),
                owner_liveness="observed_empty_owned_job",
                settlement_elapsed_seconds_upper_bound=stopped["elapsed_seconds_upper_bound"],
                time_scope=stopped["time_scope"], settlement_performed=False,
                recovery_authorized=False, run_success_authorized=False)


def inspect_stopped_pending_root_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Join the consumed owner binding and actual stop; never authorize repair.

    The measured upper bound belongs to the stopped settlement process, not to
    this read, receipt persistence or a future recovery attempt. It is not a bill.
    """
    token, current = _start(repository, run_id, cancellation_token)
    claim = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if (not isinstance(claim, dict) or claim.get("phase") != "settling"
            or "supervision_sha256" not in claim or not isinstance(claim.get("before_run"), dict)):
        raise ValueError("stopped pending settlement requires owned settling claim")
    source = {"order": current["order"], "run": claim["before_run"]}
    _limit_deadline(token, source["run"], bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    fields = _owner_fields(root, source, True)
    if claim["supervision_sha256"] != fields["supervision_sha256"]:
        raise ValueError("stopped pending settlement owner differs")
    context = prepare_seeded_tpe_order(source["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_settlement_stopped(request, source)
    reader = _FrozenCompletionReader(repository, [current], [current], token)
    pending = inspect_pending_root_finalization_settlement(reader, jobs_root, run_id, cancellation_token=token)
    reader.get_run_with_order(run_id)
    if (_owner_fields(root, source, True) != fields
            or inspect_root_settlement_stopped(request, source) != stopped):
        raise ValueError("stopped pending settlement evidence changed")
    reader.get_run_with_order(run_id)
    token.raise_if_requested("stopped_pending_root_settlement_return")
    return dict(version="seeded-tpe-root-stopped-pending-settlement-v1", run_id=run_id,
                authority_sha256=_digest(current), claim_sha256=_digest(claim),
                pending=copy.deepcopy(pending), stopped=copy.deepcopy(stopped),
                owner_liveness="observed_empty_owned_job",
                settlement_elapsed_seconds_upper_bound=stopped["elapsed_seconds_upper_bound"],
                time_scope=stopped["time_scope"], settlement_performed=False,
                recovery_authorized=False, run_success_authorized=False)


def _root_settlement_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("root settlement worker requires owned deadline")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run_with_order(root.name)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, before)
    source, start, _ = _paths(root)
    if _read(source) != _bytes(before) or _decode(_read(start)) != binding:
        raise ValueError("root settlement worker lacks matching owned start")
    report = settle_root_finalization(repository, root.parent, root.name,
                                      cancellation_token=token, _expected_before=before)
    return NodeExecutionResult(outputs={"settlement_sha256": _digest(report)})


def load_owned_root_finalization_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove a committed settlement and actual owner stop without dispatch."""
    token, current = _start(repository, run_id, cancellation_token)
    proved = load_settled_root_finalization(repository, jobs_root, run_id, cancellation_token=token)
    source = {"order": current["order"], "run": proved["settlement"]["before_run"]}
    _limit_deadline(token, source["run"], bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(source["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_settlement_stopped(request, source)
    if (proved["settlement"]["settlement_elapsed_seconds"] > stopped["elapsed_seconds_upper_bound"]
            or proved["run"] != current["run"] or repository.get_run_with_order(run_id) != current):
        raise ValueError("owned root settlement committed authority or duration differs")
    token.raise_if_requested("owned_root_settlement_reload_return")
    return {**proved, "stopped": stopped}


def execute_owned_root_finalization_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Dispatch once and independently reprove the closed result; never reclaim.

    Stop duration includes child commit/teardown, not receipt persistence or
    parent reproof. It is a separate observation, not added to the stored bill.
    """
    deadline, before = _start(repository, run_id, cancellation_token)
    _limit_deadline(deadline, before["run"], bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = _SettlementOwner(repository, request, before, deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _root_settlement_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=deadline,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_root_settlement_stopped = inspect_root_settlement_stopped(request, before)
            except Exception as inspection_error:
                error.seeded_root_settlement_stop_error = str(inspection_error)[:1000]
        raise
    stopped = inspect_root_settlement_stopped(request, before)
    proved = load_settled_root_finalization(repository, jobs_root, run_id, cancellation_token=deadline)
    if (proved["settlement"]["before_run"] != before["run"]
            or result.outputs != {"settlement_sha256": _digest(proved["settlement"])}
            or repository.get_run_with_order(run_id) != {**before, "run": proved["run"]}):
        raise ValueError("root settlement return differs from committed proof")
    return {**proved, "stopped": stopped}
