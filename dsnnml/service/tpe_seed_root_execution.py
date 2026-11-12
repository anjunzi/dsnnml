"""Registered fresh seeded training with owned process evidence, not delivery."""

import copy
import hashlib
import re
from pathlib import Path

from dsnnml._paths import io_path
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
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
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from dsnnml.service.tpe_seed_selection import inspect_seeded_selection
from dsnnml.service.tpe_supervision import (
    SeededTPEStopRecorder,
    _binding,
    inspect_seeded_tpe_stopped,
)


def _registered_root(repository, jobs_root, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("seeded root requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    order = before.get("order", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("root_job_id") != run_id or run.get("source_job_id")
            or type(run.get("attempt")) is not int or run["attempt"] != 1 or run.get("status") != "running"
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != SEEDED_CONTRACT
            or run.get("order_id") != order.get("order_id")
            or run.get("delivery_options") != order.get("delivery_options", {})
            or any(key.startswith("tpe_") for key in run)):
        raise ValueError("seeded root requires its registered fresh running authority")
    root = Path(jobs_root).absolute() / run_id
    replica = _decode(_read(root / "status.json"))
    if replica != run:
        from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader

        if isinstance(repository, _FrozenCompletionReader):
            historical = repository.historical_root_status(run_id)
            if historical is not None:
                replica = historical
    if (root.resolve(strict=True) != root or _decode(_read(root / "order.json")) != order
            or replica != run):
        raise ValueError("seeded root disk replicas differ from registered authority")
    return before


class _RegisteredSeedRoot(SeededTPEStopRecorder):
    def __init__(self, repository, request, order):
        super().__init__(request, order)
        self.repository = repository
        self.before = _registered_root(repository, self.root.parent, self.root.name)
        if self.before["order"] != order:
            raise ValueError("seeded root request order differs")
        if any(p.name.startswith(("tpe", "seeded-tpe")) for p in self.root.iterdir()):
            raise ValueError("seeded root was already consumed")

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, [self.before])
            if (_registered_root(self.repository, self.root.parent, self.root.name) != self.before
                    or any(p.name.startswith(("tpe", "seeded-tpe")) for p in self.root.iterdir())):
                raise ValueError("seeded root was already consumed or changed")
            _publish(self.root / "tpe-root-authority.json", self.before)
            super().arm()


def _seeded_root_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("seeded root requires owner deadline transport")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    before = _registered_root(repository, root.parent, root.name)
    if _decode(_read(root / "tpe-root-authority.json")) != before:
        raise ValueError("seeded root frozen authority differs")
    compiled = prepare_seeded_tpe_order(before["order"], root, root.name)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if _decode(_read(root / "tpe-supervision-start.json")) != _binding(request, before["order"], seeded=True)[1]:
        raise ValueError("seeded root has no matching owned startup")
    compiled["context"].cancellation_token = token
    token.raise_if_requested("seeded_root_initialize")
    io_path(root / "tpe").mkdir(exist_ok=False)
    search = open_seeded_search(compiled)

    def trial(journal, seed):
        return seeded_candidate_context(compiled, journal, seed)

    def terminal(phase, error=None):
        snapshot = search.read()
        value = dict(version="seeded-tpe-root-terminal-v1", run_id=root.name, phase=phase,
            identity=search._storage.identity, journal_sha256=snapshot["sha256"],
            reserved_epochs=snapshot["reserved_epochs"], elapsed_seconds=token.elapsed(),
            error_type=type(error).__name__ if error else None, delivery_performed=False)
        _publish(root / "tpe/root-terminal.json", value)
        return value

    search.initialize()
    try:
        while True:
            token.raise_if_requested("seeded_root_next_seed")
            if repository.get_run_with_order(root.name) != before:
                raise ValueError("seeded root authority changed during training")
            snapshot = search.read()
            phase = snapshot["decision"]["status"]
            if phase == "complete":
                break
            if phase == "append_event":
                search.advance(snapshot["state"]["revision"], trial, cancellation_token=token)
                continue
            if phase != "resume_pending":
                raise ValueError("seeded root search stopped: " + phase)
            journal = search.candidate(trial)
            state = journal.read()
            if state["plan"]["status"] == "completed":
                search.advance(snapshot["state"]["revision"], trial, cancellation_token=token)
                continue
            if len(state["state"]["reservations"]) != len(state["state"]["observations"]):
                raise ValueError("fresh seeded root cannot resume existing seed progress")
            seed = state["plan"]["next_seed"]
            event = journal.contract["history"][-1]
            workspace = journal._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}"
            io_path(workspace).mkdir(parents=True, exist_ok=False)
            journal.advance(state["state"]["revision"], lambda s: trial(journal, s))
            token.raise_if_requested("seeded_root_before_training")
            execute_cnn_field(trial(journal, seed), _selection_only=True)
            journal.advance(journal.read()["state"]["revision"], lambda s: trial(journal, s), complete=True)
        token.raise_if_requested("seeded_root_training_complete")
        if _registered_root(repository, root.parent, root.name) != before:
            raise ValueError("seeded root authority changed before terminal")
        return NodeExecutionResult(outputs=terminal("trials_completed"))
    except Exception as error:
        try:
            terminal("canceled" if isinstance(error, CancellationRequested) else "failed", error)
        except Exception as terminal_error:
            error.seeded_root_terminal_error = str(terminal_error)[:1000]
        raise


def execute_owned_seeded_root(repository, jobs_root, run_id, *, cancellation_token=None):
    """Train an actual registered root once; do not mark Run success or export."""
    deadline = _Deadline(3600, cancellation_token)
    before = _registered_root(repository, jobs_root, run_id)
    root = Path(jobs_root).absolute() / run_id
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    deadline.seconds = min(deadline.seconds, compiled["timeout_seconds"])
    deadline.raise_if_requested("seeded_root_dispatch")
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = _RegisteredSeedRoot(repository, request, before["order"])
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _seeded_root_worker))
    result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
        registry, request, cancellation_token=deadline,
        remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
        before_process_start=owner.arm, on_process_stopped=owner.record)
    stopped = inspect_seeded_tpe_stopped(request, before["order"])
    if (repository.get_run_with_order(run_id) != before or stopped["exitcode"] != 0 or stopped["timed_out"]
            or result.outputs != _decode(_read(root / "tpe/root-terminal.json"))):
        raise ValueError("seeded root result differs from owned terminal authority")
    deadline.raise_if_requested("seeded_root_return")
    return dict(result=result.outputs, stopped=stopped, run_success_authorized=False,
                settlement_performed=False, delivery_performed=False)


def inspect_seeded_root_result(repository, jobs_root, run_id, *, cancellation_token=None):
    """Read-only numerical root proof and fixed-seed selection, not a permit.

    The owning delivery path must still reserve/charge verification and recheck
    these records. This observation neither closes the Run nor repairs receipts.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("seeded_root_inspect_start")
    before = _registered_root(repository, jobs_root, run_id)
    root = Path(jobs_root).absolute() / run_id
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    token.seconds = min(token.seconds, compiled["timeout_seconds"])
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    paths = [root / name for name in ("tpe-root-authority.json", "tpe-supervision-start.json",
                                     "tpe-supervised-exit.json", "tpe/root-terminal.json")]
    raw = [_read(path) for path in paths]
    terminal = _decode(raw[-1])
    stopped = inspect_seeded_tpe_stopped(request, before["order"])
    elapsed = stopped["elapsed_seconds_upper_bound"]
    if (_decode(raw[0]) != before or stopped["exitcode"] != 0 or stopped["timed_out"]
            or elapsed >= compiled["timeout_seconds"]):
        raise ValueError("seeded root lacks successful bounded owned stop")
    token.seconds = min(token.seconds, compiled["timeout_seconds"] - elapsed)
    token.raise_if_requested("seeded_root_inspect_remainder")
    search = open_seeded_search(compiled)
    if (not isinstance(terminal, dict) or set(terminal) != {"version", "run_id", "phase", "identity",
            "journal_sha256", "reserved_epochs", "elapsed_seconds", "error_type", "delivery_performed"}
            or terminal["version"] != "seeded-tpe-root-terminal-v1" or terminal["run_id"] != run_id
            or terminal["phase"] != "trials_completed" or terminal["identity"] != search._storage.identity
            or terminal["error_type"] is not None or terminal["delivery_performed"] is not False
            or not _seconds(terminal["elapsed_seconds"]) or terminal["elapsed_seconds"] > elapsed
            or type(terminal["reserved_epochs"]) is not int
            or terminal["reserved_epochs"] != compiled["planned_epochs"]):
        raise ValueError("seeded root terminal differs from compiled complete training")
    selection = inspect_seeded_selection(compiled, expected_journal_sha256=terminal["journal_sha256"],
        timeout_seconds=token.seconds, cancellation_token=token)
    snapshot = search.read()
    if (snapshot["reserved_epochs"] != terminal["reserved_epochs"]
            or snapshot["sha256"] != terminal["journal_sha256"]
            or snapshot["decision"]["status"] != "complete"):
        raise ValueError("seeded root terminal differs from final journal observation")
    if ([_read(path) for path in paths] != raw or _registered_root(repository, jobs_root, run_id) != before
            or inspect_seeded_tpe_stopped(request, before["order"]) != stopped):
        raise ValueError("seeded root evidence changed during numerical verification")
    token.raise_if_requested("seeded_root_inspect_complete")
    return dict(version="seeded-tpe-root-result-v1", run_id=run_id,
        authority_sha256=hashlib.sha256(_bytes(before)).hexdigest(),
        terminal_sha256=hashlib.sha256(raw[-1]).hexdigest(), stopped_receipt_sha256=stopped["receipt_sha256"],
        terminal=terminal, stopped=stopped, selection=selection,
        verification_elapsed_seconds=token.elapsed(), run_success_authorized=False,
        settlement_performed=False, delivery_authorized=False)
