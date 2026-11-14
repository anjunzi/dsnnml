"""Owned retry-worker exit evidence bound to its exact prepared reservation."""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_audit import reuse_closed_retry_source, reuse_multi_delivery_budget
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_supervision import (
    _binding,
    _validate_stop,
    inspect_stopped_multi_tpe_retry,
    inspect_stopped_tpe_retry,
)
from dsnnml.training.tpe_replay import next_tpe_event


def _retry_binding(request, order, prepared, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    if (not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or prepared.get("child_run_id") != request.runtime.run_id
            or prepared.get("recovery_authorized") is not False
            or not isinstance(prepared.get("source_run_id"), str)
            or prepared["source_run_id"] == request.runtime.run_id):
        raise ValueError("retry supervision requires the exact prepared child")
    return root, {**binding, "version": "tpe-retry-supervision-v1",
                  "source_run_id": prepared["source_run_id"],
                  "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}


class TPERetryStopRecorder:
    """Trusted owner callbacks, never client-supplied process observations."""
    _multi = False

    def __init__(self, repository, request, order, prepared):
        from dsnnml.service.tpe_retry_preparation_supervision import _execution_prepared_snapshot

        self.repository = repository
        self.request, self.order, self.prepared = copy.deepcopy((request, order, prepared))
        self.original_prepared = copy.deepcopy(prepared)
        root, _ = _binding(self.request, self.order, multi=self._multi)
        record = repository.get_run_with_order(self.request.runtime.run_id)
        if (not isinstance(record, dict) or record["run"].get(FIELD) != self.original_prepared
                or "tpe_supervised_settlement" in record["run"]):
            raise ValueError("retry supervision requires its current original preparation")
        self.prepared = _execution_prepared_snapshot(root, record["run"], self.original_prepared)
        if self._multi and self.prepared is self.original_prepared:
            raise ValueError("vector retry supervision requires its owned import seal")
        if self.prepared is not self.original_prepared and self.prepared["remaining_seconds"] <= 0:
            raise ValueError("retry supervision has no remaining supervised budget")
        self.root, self.binding = _retry_binding(self.request, self.order, self.prepared, _multi=self._multi)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._arm()

    def _arm(self):
        from dsnnml.service.tpe_retry_preparation_supervision import _execution_prepared_snapshot

        if self.armed or self.recorded:
            raise ValueError("retry supervision already armed")
        record = self.repository.get_run_with_order(self.request.runtime.run_id)
        if (not isinstance(record, dict) or record["order"] != self.order
                or record["run"].get("status") != "running" or record["run"].get(FIELD) != self.original_prepared
                or _execution_prepared_snapshot(self.root, record["run"], self.original_prepared) != self.prepared
                or _retry_binding(self.request, self.order, self.prepared, _multi=self._multi) != (self.root, self.binding)):
            raise ValueError("retry supervision differs from prepared authority")
        if (self.root / "tpe-retry-supervised-exit.json").exists():
            raise ValueError("retry supervision already has exit evidence")
        _publish(self.root / "tpe-retry-prepared.json", self.prepared)
        _publish(self.root / "tpe-retry-supervision-start.json", self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("retry exit requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_decode(_read(self.root / "tpe-retry-supervision-start.json")) != self.binding
                or _decode(_read(self.root / "tpe-retry-prepared.json")) != self.prepared):
            raise ValueError("retry supervision intent changed")
        _publish(self.root / "tpe-retry-supervised-exit.json", {
            "binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


class MultiTPERetryStopRecorder(TPERetryStopRecorder):
    """Vector retry owner, independent of successful numerical settlement."""
    _multi = True


def inspect_multi_retry_stopped(request, order, prepared):
    """Read the vector retry's owned exit; never infer numerical completion."""
    return inspect_retry_stopped(request, order, prepared, _multi=True)


def inspect_retry_stopped(request, order, prepared, *, _multi=False):
    """Verify owned evidence against an independently supplied prepared snapshot.

    This only reports the process upper bound; terminal/SQLite reconciliation and
    subsequent retry admission must not infer success from this receipt alone.
    """
    root, binding = _retry_binding(request, order, prepared, _multi=_multi)
    start_path = root / "tpe-retry-supervision-start.json"
    exit_path = root / "tpe-retry-supervised-exit.json"
    prepared_path = root / "tpe-retry-prepared.json"
    start, raw, raw_prepared = _read(start_path), _read(exit_path), _read(prepared_path)
    receipt = _decode(raw)
    if (_decode(start) != binding or _decode(raw_prepared) != prepared or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("retry stopped evidence differs from prepared request")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if _read(start_path) != start or _read(exit_path) != raw or _read(prepared_path) != raw_prepared:
        raise ValueError("retry stopped evidence changed")
    return {"tree_exit_status": "observed_empty_owned_job", "recovery_authorized": False,
            "prepared_sha256": binding["prepared_sha256"], "receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"]}


def load_multi_retry_prepared(repository, request, order):
    """Reload vector startup evidence bound to the protected execution state."""
    return load_retry_prepared(repository, request, order, _multi=True)


def load_retry_prepared(repository, request, order, *, _multi=False):
    """Reload the immutable original snapshot, not reconstruct overwritten costs.

    Binds request/order, startup intent and protected SQLite state. This only
    loads evidence: stopped/terminal/progress inspection and recovery admission
    remain separate. An incomplete two-file startup cannot be silently reopened.
    """
    root, _ = _binding(request, order, multi=_multi)
    prepared_path = root / "tpe-retry-prepared.json"
    intent_path = root / "tpe-retry-supervision-start.json"
    raw, intent = _read(prepared_path), _read(intent_path)
    prepared = _decode(raw)
    _, binding = _retry_binding(request, order, prepared, _multi=_multi)
    record = repository.get_run_with_order(request.runtime.run_id)
    if (_decode(intent) != binding or not isinstance(record, dict) or record["order"] != order
            or not isinstance(record["run"].get(FIELD), dict)):
        raise ValueError("saved prepared snapshot lacks its request and repository binding")
    current = record["run"][FIELD]
    phase = current.get("phase")
    terminal_raw = None
    if phase == "prepared":
        from dsnnml.service.tpe_retry_preparation_supervision import _execution_prepared_snapshot

        if _execution_prepared_snapshot(root, record["run"], current) != prepared:
            raise ValueError("saved prepared snapshot differs from supervised execution balance")
        expected = current
    elif phase == "executing":
        expected = {**prepared, "phase": phase}
    elif phase in {"trials_completed", "failed", "canceled"}:
        terminal_raw = _read(root / "tpe/retry-terminal.json")
        terminal = _decode(terminal_raw)
        if (not isinstance(terminal, dict) or terminal.get("version") != "tpe-retry-terminal-v1"
                or terminal.get("phase") != phase or terminal.get("child_run_id") != request.runtime.run_id
                or terminal.get("source_run_id") != prepared["source_run_id"]):
            raise ValueError("saved prepared snapshot has an inconsistent terminal")
        expected = {**prepared, **terminal}
    else:
        raise ValueError("saved prepared snapshot has an unsupported execution phase")
    if (current != expected or repository.get_run_with_order(request.runtime.run_id) != record
            or _read(prepared_path) != raw or _read(intent_path) != intent
            or (terminal_raw is not None and _read(root / "tpe/retry-terminal.json") != terminal_raw)):
        raise ValueError("saved prepared snapshot differs from protected state or changed")
    return prepared


def _prior_authority(repository, root, prepared, token, *, _multi=False):
    """Reuse only server-protected settled ancestry, not client-declared history."""
    source_id, child_id = prepared["source_run_id"], prepared["child_run_id"]
    child = repository.get_run_with_order(child_id)
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order, prepare_tpe_order
    from dsnnml.service.tpe_retry_preparation_supervision import (
        SUCCESS,
        _paths,
        inspect_multi_retry_preparation_history,
        inspect_retry_preparation_history,
    )

    if SUCCESS in child["run"] or any(os.path.lexists(path) for stage in ("verification", "preparation")
                                      for path in _paths(root, stage)):
        context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(child["order"], root, child_id)["context"]
        request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        inspector = inspect_multi_retry_preparation_history if _multi else inspect_retry_preparation_history
        history = inspector(repository, request, child["order"], cancellation_token=token)
        if history["execution_prepared_sha256"] != hashlib.sha256(_bytes(prepared)).hexdigest():
            raise ValueError("retry settlement differs from revalidated preparation history")
    saved = child["run"].get("tpe_supervised_settlement")
    if saved is None:
        if _multi:
            return inspect_stopped_multi_tpe_retry(repository, root.parent, source_id, child_id,
                                                    cancellation_token=token, _historical=True)
        return inspect_stopped_tpe_retry(repository, root.parent, source_id, child_id,
                                         cancellation_token=token, _historical=True)
    parent = repository.get_run_with_order(source_id)
    if (not isinstance(saved, dict) or saved.get("settlement_performed") is not True
            or saved.get("recovery_authorized") is not False
            or saved.get("prepared_sha256") != hashlib.sha256(_bytes(prepared)).hexdigest()
            or saved.get("source_run_id") != source_id or saved.get("child_run_id") != child_id
            or not isinstance(parent, dict) or parent["order"] != child["order"]
            or child["run"].get("source_job_id") != source_id or parent["run"].get("status") != "failed"
            or child["run"].get("root_job_id") != parent["run"].get("root_job_id")
            or type(child["run"].get("attempt")) is not int or type(parent["run"].get("attempt")) is not int
            or child["run"]["attempt"] != parent["run"]["attempt"] + 1):
        raise ValueError("settled retry ancestry is not protected direct evidence")
    from dsnnml.service.tpe_cnn_execution import tpe_search_identity
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    spec = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(child["order"], root, child_id)
    spec["context"].cancellation_token = token
    identity, _ = tpe_search_identity(spec["context"], spec["spec"], spec["timeout_seconds"], spec["max_reserved_epochs"])
    if identity != saved.get("identity") or identity != prepared["plan"]["authority"]["identity"]:
        raise ValueError("settled retry implementation or data changed")
    return prepared["plan"]["authority"]


def _check_saved_report(repository, child_id, report):
    saved = repository.get_run_with_order(child_id)["run"].get("tpe_supervised_settlement")
    if saved is not None and saved != {**report, "settlement_performed": True}:
        raise ValueError("settled retry evidence differs from its protected receipt")
    return report


@reuse_multi_delivery_budget
def inspect_multi_retry_settlement(repository, request, order, prepared, *, cancellation_token=None):
    """Reconcile a vector committed terminal with its owner and original budget."""
    return inspect_retry_settlement(repository, request, order, prepared,
                                     cancellation_token=cancellation_token, _multi=True)


def inspect_retry_settlement(repository, request, order, prepared, *, cancellation_token=None, _uncommitted=False,
                             _multi=False, _committed_interrupted=False):
    """Reconcile committed terminal evidence and supervisor time without writing.

    Requires an existing terminal and matching SQLite commit. An executing Run
    after a hard exit or ambiguous commit needs separate reconciliation. The
    report replaces execution elapsed with its supervisor upper bound, never
    adds the two; it is neither a persisted settlement nor recovery authority.
    """
    root, binding = _retry_binding(request, order, prepared, _multi=_multi)
    if type(_committed_interrupted) is not bool or (_committed_interrupted and (_uncommitted or _multi)):
        raise ValueError("committed interruption requires its separate scalar settlement mode")
    handoff = None
    if _committed_interrupted:
        from dsnnml.service.linux_tpe_preexport import inspect_committed_training_handoff

        handoff = inspect_committed_training_handoff(root, binding)
    source_id, child_id = prepared["source_run_id"], prepared["child_run_id"]
    identity = prepared["plan"]["authority"]["identity"]
    journal = TPEProposalJournal(root / "tpe/journal", identity)

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_settlement_inspection")
        raw_start = _read(root / "tpe/retry-start.json") if os.path.lexists(root / "tpe/retry-start.json") else None
        if raw_start is None:
            from dsnnml.service.tpe_retry_preparation_supervision import (
                SUCCESS,
                _import_evidence,
                inspect_multi_retry_preparation_history,
                inspect_retry_preparation_history,
            )

            inspector = inspect_multi_retry_preparation_history if _multi else inspect_retry_preparation_history
            history = inspector(repository, request, order, cancellation_token=cancellation_token)
            if not history["execution_claimed"] or history["execution_prepared_sha256"] != binding["prepared_sha256"]:
                raise ValueError("unstarted terminal differs from its claimed preparation")
            original = repository.get_run_with_order(child_id)["run"][SUCCESS]["preparation"]["result"]
            imports, inherited = (_import_evidence(root, order, original["plan"], cancellation_token, _multi=True)
                                  if _multi else _import_evidence(root, order, original["plan"], cancellation_token))
            if imports != original["imports"] or inherited != original["inherited_journal"]:
                raise ValueError("unstarted terminal has changed numerical imports")
            if os.path.lexists(root / "tpe/retry-start.json"):
                raise ValueError("unstarted terminal acquired start evidence during inspection")
        return (repository.get_run_with_order(child_id), raw_start,
                _read(root / "tpe/retry-terminal.json"), journal.read(),
                inspect_retry_stopped(request, order, prepared, _multi=_multi),
                _prior_authority(repository, root, prepared, cancellation_token, _multi=_multi))

    observed = observe()
    child, start_raw, terminal_raw, snapshot, stopped, source = observed
    if source != prepared["plan"]["authority"]:
        raise ValueError("retry source differs from prepared authority")
    expected_start = {"version": "tpe-retry-start-v1", "identity": identity,
                      "source_run_id": source_id, "child_run_id": child_id,
                      "prepared_sha256": binding["prepared_sha256"],
                      "prior_charged_seconds": prepared["charged_seconds"],
                      "reserved_epochs": prepared["reserved_epochs"]}
    terminal = _decode(terminal_raw)
    keys = {"version", "identity", "source_run_id", "child_run_id", "phase", "execution_elapsed_seconds",
            "charged_seconds", "remaining_seconds", "reserved_epochs", "replay_reserved_epochs",
            "journal_sha256", "journal_revision", "error_type", "recovery_authorized"}
    if ((start_raw is not None and _decode(start_raw) != expected_start) or not isinstance(terminal, dict) or set(terminal) != keys
            or terminal["version"] != "tpe-retry-terminal-v1" or terminal["identity"] != identity
            or terminal["source_run_id"] != source_id or terminal["child_run_id"] != child_id
            or terminal["recovery_authorized"] is not False
            or not isinstance(child, dict) or child["order"] != order
            or child["run"].get(FIELD) != ({**prepared, "phase": "executing"}
                                         if _uncommitted else {**prepared, **terminal})):
        raise ValueError("retry terminal, preparation and SQLite commit disagree")
    state = snapshot["state"]
    extra = prepared["reserved_epochs"] - prepared["inherited_journal"]["historical_reserved_epochs"]
    if (type(terminal["journal_revision"]) is not int or terminal["journal_revision"] != state["revision"]
            or terminal["journal_sha256"] != snapshot["sha256"]
            or type(terminal["replay_reserved_epochs"]) is not int or terminal["replay_reserved_epochs"] != extra
            or type(terminal["reserved_epochs"]) is not int
            or terminal["reserved_epochs"] != state["epoch_budget"]["reserved"] + extra
            or extra < 0 or terminal["reserved_epochs"] > state["epoch_budget"]["limit"]):
        raise ValueError("retry terminal journal or cumulative epoch accounting differs")
    prefix = root / "tpe/journal" / f"{prepared['inherited_journal']['revision']:04d}.json"
    if hashlib.sha256(_read(prefix)).hexdigest() != prepared["inherited_journal"]["sha256"]:
        raise ValueError("retry journal lost its inherited prefix")
    elapsed = terminal["execution_elapsed_seconds"]
    if (not all(_seconds(terminal[key]) for key in ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))
            or terminal["charged_seconds"] != prepared["charged_seconds"] + elapsed
            or terminal["remaining_seconds"] != max(0., prepared["remaining_seconds"] - elapsed)
            or stopped["elapsed_seconds_upper_bound"] < elapsed):
        raise ValueError("retry execution or supervision time accounting differs")
    replay = next_tpe_event(state["spec"], state["history"], cancellation_token=cancellation_token)
    phase, error = terminal["phase"], terminal["error_type"]
    if _committed_interrupted and phase != "trials_completed":
        raise ValueError("committed interruption requires a committed successful training terminal")
    if start_raw is None and phase not in {"failed", "canceled"}:
        raise ValueError("missing retry start cannot prove completed training")
    if phase == "trials_completed":
        if (error is not None or replay["status"] != "complete" or elapsed >= prepared["remaining_seconds"]
                or (not _uncommitted and not _committed_interrupted
                    and (stopped["timed_out"] or stopped["exitcode"] != 0))):
            raise ValueError("retry completion conflicts with search or process outcome")
    elif phase not in {"failed", "canceled"} or not isinstance(error, str) or not 1 <= len(error) <= 128:
        raise ValueError("retry terminal phase or error is invalid")
    if observe() != observed:
        raise ValueError("retry settlement evidence changed during inspection")
    if _committed_interrupted and inspect_committed_training_handoff(root, binding) != handoff:
        raise ValueError("committed interruption stop proof changed during inspection")
    charged = prepared["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    remaining = max(0., prepared["remaining_seconds"] - stopped["elapsed_seconds_upper_bound"])
    report = {"version": ("tpe-committed-interrupted-settlement-evidence-v1" if _committed_interrupted else
                          "tpe-uncommitted-settlement-evidence-v1" if _uncommitted else "tpe-retry-settlement-evidence-v1"),
            "identity": identity, "source_run_id": source_id, "child_run_id": child_id,
            "phase": "committed_interrupted" if _committed_interrupted else "commit_uncertain" if _uncommitted else phase,
            "terminal_phase": phase,
            "prepared_sha256": binding["prepared_sha256"], "terminal_sha256": hashlib.sha256(terminal_raw).hexdigest(),
            "stopped_receipt_sha256": stopped["receipt_sha256"], "journal_sha256": snapshot["sha256"],
            "execution_seconds_observed": elapsed, "execution_seconds_upper_bound": stopped["elapsed_seconds_upper_bound"],
            "charged_seconds": charged, "remaining_seconds": remaining, "time_budget_exhausted": remaining == 0,
            "reserved_epochs": terminal["reserved_epochs"], "settlement_performed": False, "recovery_authorized": False}
    if _committed_interrupted:
        report.update(exitcode=stopped["exitcode"], supervisor_timed_out=stopped["timed_out"])
    return _check_saved_report(repository, child_id, report)


def inspect_committed_interrupted_retry(repository, request, order, prepared, *, cancellation_token=None):
    """A committed result with abnormal owner-loss stop is not normal success."""
    return inspect_retry_settlement(repository, request, order, prepared, cancellation_token=cancellation_token,
                                     _committed_interrupted=True)


def inspect_multi_uncommitted_retry(repository, request, order, prepared, *, cancellation_token=None):
    """Prove a vector terminal without its SQLite commit, not training success."""
    return inspect_retry_settlement(repository, request, order, prepared,
                                     cancellation_token=cancellation_token, _uncommitted=True, _multi=True)


def inspect_uncommitted_retry(repository, request, order, prepared, *, cancellation_token=None):
    """Verify a stopped worker's terminal file while SQLite remains executing.

    File contents are checked, not promoted to a committed result. A nonzero
    exit after publication cannot approve delivery or allow the same Run again.
    """
    return inspect_retry_settlement(repository, request, order, prepared,
                                    cancellation_token=cancellation_token, _uncommitted=True)


@reuse_multi_delivery_budget
def inspect_multi_interrupted_retry(repository, request, order, prepared, *, cancellation_token=None):
    """Bill an owned vector interruption without inventing a terminal or progress."""
    return inspect_interrupted_retry(repository, request, order, prepared,
                                      cancellation_token=cancellation_token, _multi=True)


def inspect_interrupted_retry(repository, request, order, prepared, *, cancellation_token=None, _multi=False):
    """Charge a stopped executing worker with no terminal, never infer progress.

    A missing start requires unchanged, numerically verified original imports.
    After a published start, checkpoint tensors must still be inspected before
    any future recovery. No terminal is fabricated.
    """
    root, binding = _retry_binding(request, order, prepared, _multi=_multi)
    if not os.path.lexists(root / "tpe/retry-start.json"):
        return _inspect_unstarted_retry(repository, request, order, prepared,
                                        cancellation_token=cancellation_token, claimed=True, _multi=_multi)
    source_id, child_id = prepared["source_run_id"], prepared["child_run_id"]
    identity = prepared["plan"]["authority"]["identity"]
    journal = TPEProposalJournal(root / "tpe/journal", identity)

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_interrupted_retry_inspection")
        if os.path.lexists(root / "tpe/retry-terminal.json"):
            raise ValueError("interrupted retry inspection requires an absent terminal")
        return (repository.get_run_with_order(child_id), _read(root / "tpe/retry-start.json"), journal.read(),
                inspect_retry_stopped(request, order, prepared, _multi=_multi),
                _prior_authority(repository, root, prepared, cancellation_token, _multi=_multi))

    observed = observe()
    child, raw_start, snapshot, stopped, source = observed
    if (source != prepared["plan"]["authority"] or not isinstance(child, dict) or child["order"] != order
            or child["run"].get(FIELD) != {**prepared, "phase": "executing"}
            or _decode(raw_start) != {"version": "tpe-retry-start-v1", "identity": identity,
                "source_run_id": source_id, "child_run_id": child_id,
                "prepared_sha256": binding["prepared_sha256"],
                "prior_charged_seconds": prepared["charged_seconds"], "reserved_epochs": prepared["reserved_epochs"]}):
        raise ValueError("interrupted retry start, preparation or authority differs")
    state = snapshot["state"]
    prefix = root / "tpe/journal" / f"{prepared['inherited_journal']['revision']:04d}.json"
    if hashlib.sha256(_read(prefix)).hexdigest() != prepared["inherited_journal"]["sha256"]:
        raise ValueError("interrupted retry lost its inherited journal")
    extra = prepared["reserved_epochs"] - prepared["inherited_journal"]["historical_reserved_epochs"]
    reserved = state["epoch_budget"]["reserved"] + extra
    if extra < 0 or reserved > state["epoch_budget"]["limit"]:
        raise ValueError("interrupted retry cumulative epoch budget differs")
    next_tpe_event(state["spec"], state["history"], cancellation_token=cancellation_token)
    if observe() != observed:
        raise ValueError("interrupted retry evidence changed")
    upper = stopped["elapsed_seconds_upper_bound"]
    return _check_saved_report(repository, child_id, {"version": "tpe-interrupted-settlement-evidence-v1", "identity": identity,
            "source_run_id": source_id, "child_run_id": child_id, "phase": "interrupted",
            "prepared_sha256": binding["prepared_sha256"], "start_sha256": hashlib.sha256(raw_start).hexdigest(),
            "terminal_sha256": None, "journal_sha256": snapshot["sha256"],
            "stopped_receipt_sha256": stopped["receipt_sha256"], "exitcode": stopped["exitcode"],
            "execution_seconds_observed": None, "execution_seconds_upper_bound": upper,
            "charged_seconds": prepared["charged_seconds"] + upper,
            "remaining_seconds": max(0., prepared["remaining_seconds"] - upper),
            "time_budget_exhausted": upper >= prepared["remaining_seconds"], "reserved_epochs": reserved,
            "settlement_performed": False, "recovery_authorized": False,
            "pending_checks": ["checkpoint_numerical_progress", "next_run_admission"]})


def inspect_multi_preclaim_retry(repository, request, order, prepared, *, cancellation_token=None):
    """Prove untouched vector imports after an owned stop without execution claim."""
    return _inspect_unstarted_retry(repository, request, order, prepared,
                                     cancellation_token=cancellation_token, claimed=False, _multi=True)


def inspect_preclaim_retry(repository, request, order, prepared, *, cancellation_token=None):
    """Bill a stopped unclaimed worker only after revalidating intact imports.

    A stop, including exit code zero, is never promoted to training completion.
    Corrupt source/import evidence remains unbillable here, not a zero-cost retry.
    """
    return _inspect_unstarted_retry(repository, request, order, prepared,
                                    cancellation_token=cancellation_token, claimed=False)


def _inspect_unstarted_retry(repository, request, order, prepared, *, cancellation_token, claimed, _multi=False):
    """Prove no numerical progress before billing an owned stopped attempt."""
    from dsnnml.service.tpe_retry_preparation_supervision import (
        SUCCESS,
        _import_evidence,
        inspect_multi_retry_preparation_history,
        inspect_retry_preparation_history,
    )

    root, binding = _retry_binding(request, order, prepared, _multi=_multi)

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_preclaim_inspection")
        before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
        if (not isinstance(before, dict) or before["order"] != order
                or before["run"].get(FIELD, {}).get("phase") != ("executing" if claimed else "prepared")
                or before["run"].get("status") not in {"running", "failed"}
                or load_retry_prepared(repository, request, order, _multi=_multi) != prepared):
            raise ValueError("preclaim settlement requires its stopped unchanged prepared authority")
        if any(os.path.lexists(root / "tpe" / name) for name in ("retry-start.json", "retry-terminal.json")):
            raise ValueError("preclaim settlement cannot accept execution start or terminal artifacts")
        inspector = inspect_multi_retry_preparation_history if _multi else inspect_retry_preparation_history
        history = inspector(repository, request, order, cancellation_token=cancellation_token)
        if history["execution_claimed"] is not claimed or history["execution_prepared_sha256"] != binding["prepared_sha256"]:
            raise ValueError("preclaim settlement differs from its original execution budget")
        original = before["run"][SUCCESS]["preparation"]["result"]
        imports, inherited = (_import_evidence(root, order, original["plan"], cancellation_token, _multi=True)
                              if _multi else _import_evidence(root, order, original["plan"], cancellation_token))
        if imports != original["imports"] or inherited != original["inherited_journal"]:
            raise ValueError("preclaim settlement imports changed despite absent claim")
        stopped = inspect_retry_stopped(request, order, prepared, _multi=_multi)
        if (repository.get_run_with_order(request.runtime.run_id) != before
                or any(os.path.lexists(root / "tpe" / name) for name in ("retry-start.json", "retry-terminal.json"))):
            raise ValueError("preclaim settlement changed during inspection")
        return before, history, stopped

    observed = observe()
    if observe() != observed:
        raise ValueError("preclaim settlement evidence changed")
    _, history, stopped = observed
    upper = stopped["elapsed_seconds_upper_bound"]
    report = {"version": "tpe-claimed-unstarted-settlement-evidence-v1" if claimed else "tpe-preclaim-settlement-evidence-v1",
              "identity": prepared["plan"]["authority"]["identity"],
              "source_run_id": prepared["source_run_id"], "child_run_id": request.runtime.run_id,
              "phase": "claimed_unstarted" if claimed else "preclaim_stopped", "prepared_sha256": binding["prepared_sha256"],
              "stopped_receipt_sha256": stopped["receipt_sha256"], "journal_sha256": history["current_journal_sha256"],
              "exitcode": stopped["exitcode"], "supervisor_timed_out": stopped["timed_out"],
              "execution_seconds_observed": None, "execution_seconds_upper_bound": upper,
              "charged_seconds": prepared["charged_seconds"] + upper,
              "remaining_seconds": max(0., prepared["remaining_seconds"] - upper),
              "time_budget_exhausted": upper >= prepared["remaining_seconds"],
              "reserved_epochs": prepared["reserved_epochs"], "training_claimed": claimed,
              "recovery_authorized": False, "settlement_performed": False}
    _bytes(report)
    return _check_saved_report(repository, request.runtime.run_id, report)


@reuse_closed_retry_source
def inspect_closed_retry_source(repository, workspace, source_id, expected_identity, *, cancellation_token=None):
    """Read one closed direct source and revalidate its protected cumulative bill."""
    return _inspect_closed_retry_source(repository, workspace, source_id, expected_identity,
                                        cancellation_token=cancellation_token, multi=False)


def inspect_closed_multi_retry_source(repository, workspace, source_id, expected_identity, *, cancellation_token=None):
    """Revalidate a failed vector training source without resetting its budget."""
    return _inspect_closed_retry_source(repository, workspace, source_id, expected_identity,
                                        cancellation_token=cancellation_token, multi=True)


def _inspect_closed_retry_source(repository, workspace, source_id, expected_identity, *, cancellation_token, multi):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import (
        MULTI_CONTRACT,
        prepare_multi_tpe_order,
        prepare_tpe_order,
    )

    before = repository.get_run_with_order(source_id)
    if not isinstance(before, dict) or before["run"].get("status") != "failed":
        raise ValueError("settled retry source must be a failed Run")
    saved = before["run"].get("tpe_supervised_settlement")
    if multi:
        if before["run"].get("internal_execution_contract") != MULTI_CONTRACT:
            raise ValueError("vector retry source requires its vector contract")
        if "tpe_retry_preparation_settlement" in before["run"]:
            from dsnnml.service.tpe_retry_preparation_supervision import (
                inspect_closed_multi_retry_preparation_source,
            )

            return inspect_closed_multi_retry_preparation_source(repository, workspace, source_id, expected_identity,
                                                                 cancellation_token=cancellation_token)
        if (not isinstance(saved, dict) or saved.get("settlement_performed") is not True
                or saved.get("recovery_authorized") is not False or saved.get("identity") != expected_identity):
            raise ValueError("vector source requires protected cumulative retry settlement")
    if "tpe_retry_preparation_settlement" in before["run"]:
        from dsnnml.service.tpe_retry_preparation_supervision import (
            inspect_closed_retry_preparation_source,
        )

        return inspect_closed_retry_preparation_source(repository, workspace, source_id, expected_identity,
                                                       cancellation_token=cancellation_token)
    context = (prepare_multi_tpe_order if multi else prepare_tpe_order)(before["order"], workspace, source_id)["context"]
    request = NodeExecutionRequest(f"{source_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    prepared = (load_multi_retry_prepared if multi else load_retry_prepared)(repository, request, before["order"])
    if not isinstance(saved, dict) or saved.get("identity") != expected_identity:
        raise ValueError("retry source lacks its current-identity supervised settlement")
    inspectors = ({"interrupted": inspect_multi_interrupted_retry, "commit_uncertain": inspect_multi_uncommitted_retry,
                  "failed": inspect_multi_retry_settlement, "preclaim_stopped": inspect_multi_preclaim_retry,
                  "claimed_unstarted": inspect_multi_interrupted_retry} if multi else {
                 "interrupted": inspect_interrupted_retry, "commit_uncertain": inspect_uncommitted_retry,
                 "trials_completed": inspect_retry_settlement, "failed": inspect_retry_settlement,
                 "canceled": inspect_retry_settlement, "preclaim_stopped": inspect_preclaim_retry,
                 "claimed_unstarted": inspect_interrupted_retry})
    inspector = inspectors.get(saved.get("phase"))
    if inspector is None:
        raise ValueError("unsupported settled retry source phase")
    report = inspector(repository, request, before["order"], prepared, cancellation_token=cancellation_token)
    if not multi and report["phase"] in {"interrupted", "preclaim_stopped", "claimed_unstarted", "commit_uncertain", "failed"}:
        root = request.runtime.local_workspace()
        receipt = _decode(_read(root / "tpe-retry-supervised-exit.json"))
        if "linux" in receipt["stopped"]:
            from dsnnml.service.linux_tpe_reconcile import inspect_closed_training_handoff
            inspect_closed_training_handoff(repository, root, request, before["order"], prepared, report,
                                             cancellation_token=cancellation_token)
    if repository.get_run_with_order(source_id) != before:
        raise ValueError("settled retry source changed during inspection")
    return {**report, "phase": "failed", "source_kind": "supervised_retry", "source_run_id": source_id,
            "source_terminal_phase": report["phase"], "evidence_status": "verified",
            "tree_exit_status": "observed_empty_owned_job"}


def settle_multi_retry_supervision(repository, request, order, prepared, *, cancellation_token=None,
                                   interrupted=False, uncommitted=False, preclaim=False):
    """Commit a revalidated vector terminal bill; neither close nor redeliver."""
    return settle_retry_supervision(repository, request, order, prepared,
                                     cancellation_token=cancellation_token, interrupted=interrupted,
                                     uncommitted=uncommitted, preclaim=preclaim, _multi=True)


def settle_retry_supervision(repository, request, order, prepared, *, cancellation_token=None,
                             interrupted=False, uncommitted=False, preclaim=False, _multi=False,
                             _precommit_check=None, committed_interrupted=False):
    """Persist one verified report in the existing Run transaction, idempotently.

    Does not change the Run outcome, grant recovery, or rewrite worker terminal
    evidence. Missing-terminal accounting must be explicitly selected; it does
    not silently replace a failed complete-terminal check or permit recovery.
    """
    field = "tpe_supervised_settlement"
    modes = (interrupted, uncommitted, preclaim, committed_interrupted)
    if any(type(flag) is not bool for flag in modes) or sum(modes) > 1 or (_multi and committed_interrupted):
        raise ValueError("settlement modes must be mutually exclusive booleans")
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT

    source_id, child_id = prepared["source_run_id"], prepared["child_run_id"]
    before = capture_delivery_authorities(repository, repository.get_run_with_order(child_id),
                                          cancellation_token=cancellation_token, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if len(before) < 2 or before[-2]["run"]["job_id"] != source_id:
        raise ValueError("retry settlement requires its complete direct source ancestry")
    if _multi:
        inspector = (inspect_multi_preclaim_retry if preclaim else inspect_multi_interrupted_retry if interrupted else
                     inspect_multi_uncommitted_retry if uncommitted else inspect_multi_retry_settlement)
    else:
        inspector = (inspect_committed_interrupted_retry if committed_interrupted else
                     inspect_preclaim_retry if preclaim else inspect_interrupted_retry if interrupted else
                     inspect_uncommitted_retry if uncommitted else inspect_retry_settlement)
    report = inspector(repository, request, order, prepared, cancellation_token=cancellation_token)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_supervision_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, before)
        if _precommit_check is not None:
            _precommit_check()
        existing = before[-1]["run"].get(field)
        if existing is not None:
            if existing != saved:
                raise ValueError("TPE supervisor settlement conflicts with committed evidence")
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("tpe_supervision_before_commit")
            return existing, True
        repository._upsert_run(connection, {**before[-1]["run"], field: saved})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_supervision_before_commit")
    return saved, False
