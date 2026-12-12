"""Internal fresh CPU TPE trial loop, not a public executor or retry authority.

Owns one attempt and a cooperative wall-time limit including replay/verification.
Terminal receipts pin its journal; missing receipts never imply zero elapsed time.
Cross-Run recovery, selected delivery and the full architecture matrix follow.
"""

import copy
import hashlib
import itertools
import json
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path

from dsnnml._paths import io_path
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.tpe_journal import MAX_BYTES, MAX_RESERVED_EPOCHS, TPEProposalJournal


class _Deadline:
    def __init__(self, seconds, token):
        self.started = time.monotonic()
        self.seconds, self.token = seconds, token

    def elapsed(self):
        return max(0., time.monotonic() - self.started)

    @property
    def is_requested(self):
        # Preserve the executor's cancellation grace path. Expiry is a timeout,
        # not an operator cancellation; nested clocks must still be consulted.
        if self.token is not None and getattr(self.token, "is_requested", False):
            return True
        self.raise_if_requested("deadline_process_poll")
        return False

    @property
    def reason(self):
        return getattr(self.token, "reason", "")

    def raise_if_requested(self, safe_point=""):
        if self.token is not None:
            self.token.raise_if_requested(safe_point)
        if self.elapsed() >= self.seconds:
            raise TimeoutError("TPE cooperative time budget exhausted at " + safe_point)


def _publish(path, value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(encoded) > MAX_BYTES:
        raise ValueError("TPE attempt receipt exceeds byte budget")
    path = io_path(path)
    temporary = path.with_name(".pending-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _with_parameters(context, parameters):
    return replace(context, payload={"parameters": parameters}, envelope=(
        replace(context.envelope, parameters=parameters) if context.envelope else None))


def tpe_search_identity(context, spec, timeout_seconds, max_reserved_epochs):
    """Reconstruct current source/data identity; never read an attempt's claims."""
    from dsnnml.service.cnn_execution import _parameters
    from dsnnml.service.cnn_search_resume import search_identity

    context = _with_parameters(context, _parameters(context))
    data = {"contract": "tpe-cnn-trials-v1", "search": search_identity(context), "spec": spec,
            "timeout_seconds": timeout_seconds, "max_reserved_epochs": max_reserved_epochs,
            "implementation": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("tpe_cnn_execution.py", "tpe_cnn_evidence.py", "tpe_journal.py", "tpe_order_contract.py",
                             "tpe_checkpoint_import.py", "tpe_retry_plan.py", "tpe_retry_reservation.py",
                             "tpe_retry_preparation.py", "tpe_retry_execution.py", "tpe_retry_supervision.py",
                             "tpe_retry_authority.py", "tpe_supervision.py", "tpe_retry_registration.py",
                             "tpe_selection.py", "tpe_delivery_reservation.py", "tpe_delivery_execution.py",
                             "tpe_export_supervision.py", "tpe_publication.py", "tpe_delivery_recovery.py",
                             "tpe_delivery_recovery_execution.py", "tpe_delivery_recovery_supervision.py",
                             "tpe_delivery_authority.py", "tpe_delivery_audit.py",
                             "tpe_delivery_preparation_supervision.py", "tpe_completion.py", "tpe_root_dispatch.py",
                             "tpe_delivery_dispatch.py", "tpe_retry_preparation_supervision.py", "tpe_training_dispatch.py",
                             "tpe_failure.py", "tpe_failure_completion.py", "tpe_delivery_failure.py",
                             "tpe_stage_cancellation.py", "tpe_lifecycle.py", "tpe_queue.py",
                             "tpe_cancellation.py", "tpe_unstarted.py", "tpe_manager.py", "tpe_admission.py", "order_repository.py",
                             "linux_tpe_process.py", "linux_tpe_binding.py", "linux_tpe_reconcile.py", "linux_tpe_preexport.py",
                             "linux_tpe_postexport.py",
                             "tpe_selection_supervision.py", "tpe_finalization_supervision.py",
                             "tpe_data_preview.py", "tpe_data_access.py", "tpe_retry_admission.py", "tpe_queue_coordination.py", "job_manager.py")}}
    replay_path = Path(__file__).parents[1] / "training/tpe_replay.py"
    data["implementation"]["tpe_replay.py"] = hashlib.sha256(replay_path.read_bytes()).hexdigest()
    if spec.get("version") == "finite-tpe-multi-objective-replay-v1":
        for name in ("training/tpe_multi_selection.py", "training/hpo.py",
                     "domain/cnn_search_objectives.py", "service/tpe_multi_root_dispatch.py",
                     "service/tpe_multi_delivery_dispatch.py", "service/tpe_multi_training_dispatch.py",
                     "service/tpe_multi_lifecycle.py"):
            data["implementation"][name] = hashlib.sha256(
                (Path(__file__).parents[1] / name).read_bytes()).hexdigest()
    identity = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return identity, data


def execute_tpe_cnn_trials(context, spec, *, timeout_seconds=120, max_reserved_epochs=256):
    """Run committed suggestions serially; return trial evidence, never a model.

    This internal entry accepts a trusted fresh context, not client fields. It
    cannot be invoked again in the same workspace to reset an exhausted budget.
    The caller must enforce isolation/ownership and handle process termination.
    """
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
    from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
    from dsnnml.training.tpe_replay import next_tpe_event

    if type(timeout_seconds) not in (int, float) or not 1 <= timeout_seconds <= 3600:
        raise ValueError("TPE timeout_seconds must be finite and in [1,3600]")
    if type(max_reserved_epochs) is not int or not 1 <= max_reserved_epochs <= MAX_RESERVED_EPOCHS:
        raise ValueError("invalid TPE epoch budget")
    if (context.component != "CNNFieldEncoder" or context.runtime is None or context.runtime.device != "cpu"
            or set(context.runtime.metadata) - {"executor", "defer_cnn_checkpoint_cleanup"}
            or {"hpo", "incremental"}.intersection(context.parameters)):
        raise ValueError("internal TPE trials require a fresh ordinary CPU CNN context")
    token = _Deadline(timeout_seconds, context.cancellation_token)
    spec = copy.deepcopy(spec)
    next_tpe_event(spec, [], cancellation_token=token)  # Bounded spec/version validation, no training.
    if set(spec["space"]) - {"lr", "batch_size", "kernel_size", "component_definition"}:
        raise ValueError("TPE trial adapter supports lr, batch_size, kernel_size and pinned CNN definitions")
    context = replace(context, cancellation_token=token)
    base = _parameters(context)
    if "component_definition" in spec["space"]:
        from dsnnml.domain.cnn_search import plan_cnn_search

        # Validate catalog identities against the base definition too, including
        # unselected choices, before allocating any attempt or training budget.
        plan_cnn_search({**base, "hpo": {"search_space": spec["space"], "max_trials": spec["max_trials"],
                                        "timeout_seconds": timeout_seconds, "seed": spec["seed"]}})
    # Validate every finite combination before owning any attempt directory.
    names = sorted(spec["space"])
    for values in itertools.product(*(spec["space"][name] for name in names)):
        token.raise_if_requested("tpe_parameter_preflight")
        _parameters(_with_parameters(context, {**base, **dict(zip(names, values))}))
    context = _with_parameters(context, base)
    identity, identity_data = tpe_search_identity(context, spec, timeout_seconds, max_reserved_epochs)
    root = context.runtime.local_workspace().absolute() / "tpe"
    if root.resolve() != root:
        raise ValueError("TPE attempt requires an owned non-redirected path")
    token.raise_if_requested("tpe_before_attempt")
    root.mkdir(exist_ok=False)
    journal = TPEProposalJournal(root / "journal", identity)

    def finish(phase, error=None):
        # Read/hash first so the recorded observation includes journal verification.
        snapshot = journal.read() if journal.directory.exists() else None
        if phase == "trials_completed":
            token.raise_if_requested("tpe_terminal_verification")
        receipt = {"version": "tpe-attempt-time-v1", "identity": identity,
                   "run_id": context.runtime.run_id, "phase": phase,
                   "timeout_seconds": timeout_seconds, "prior_elapsed_seconds": 0.,
                   "elapsed_seconds_observed": token.elapsed(), "recovery_authorized": False,
                   "journal_revision": snapshot["state"]["revision"] if snapshot else None,
                   "journal_sha256": snapshot["sha256"] if snapshot else None,
                   "reserved_epochs": snapshot["state"]["epoch_budget"]["reserved"] if snapshot else None,
                   "error_type": type(error).__name__ if error else None}
        receipt["elapsed_seconds_total"] = receipt["prior_elapsed_seconds"] + receipt["elapsed_seconds_observed"]
        if phase == "trials_completed" and receipt["elapsed_seconds_total"] >= timeout_seconds:
            raise TimeoutError("TPE time budget exhausted while preparing terminal receipt")
        _publish(root / "attempt-terminal.json", receipt)
        return receipt, snapshot

    try:
        _publish(root / "attempt-start.json", {"version": "tpe-attempt-start-v1", "identity": identity,
                 "run_id": context.runtime.run_id, "identity_data": identity_data})
        journal.initialize(spec, max_reserved_epochs=max_reserved_epochs, cancellation_token=token)
        revision = 0
        while True:
            token.raise_if_requested("tpe_before_suggestion")
            proposal = journal.propose(revision, cancellation_token=token)
            revision = proposal["revision"]
            if proposal["status"] == "complete":
                break
            if proposal["status"] == "suggestion_budget_exhausted":
                raise RuntimeError("TPE suggestion budget exhausted before enough unique candidates")
            if proposal["status"] != "append_event":
                raise ValueError("fresh TPE attempt encountered an unexpected pending or failed event")
            event = proposal["event"]
            if event["kind"] == "duplicate":
                continue
            parameters = _parameters(_with_parameters(context, {**base, **event["params"]}))
            fingerprint = candidate_fingerprint(identity, event, parameters)
            trial_root = root / f"trial-{event['number'] + 1:03d}"
            trial_root.mkdir()
            trial = _with_parameters(context, parameters)
            trial = replace(trial, execution_fingerprint=fingerprint,
                envelope=replace(trial.envelope, execution_fingerprint=fingerprint) if trial.envelope else None,
                runtime=NodeRuntimeResources.from_local_workspace(context.runtime.run_id, trial_root,
                    device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))
            revision = journal.reserve_cnn(revision, trial)["revision"]
            token.raise_if_requested("tpe_before_candidate_training")
            execute_cnn_field(trial, _selection_only=True)
            revision = journal.complete_cnn(revision, trial)["revision"]
        token.raise_if_requested("tpe_before_trials_finish")
        terminal, snapshot = finish("trials_completed")
        return {"terminal": terminal, "journal": snapshot, "attempt": str(root),
                "delivery_performed": False, "test_used_for_selection": False}
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error)
        except Exception as receipt_error:
            error.tpe_terminal_receipt_error = str(receipt_error)[:1000]
        raise
