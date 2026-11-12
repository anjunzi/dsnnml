"""Unified read-only Transformer recovery observation, not an execution permit."""

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from dsnnml.service.anomaly_search_evidence import (
    search_identity,
    trial_checkpoint,
    trial_fingerprint,
)
from dsnnml.service.anomaly_search_numerical import (
    inspect_active_candidate,
    inspect_completed_candidate,
)
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.anomaly_search_recovery_plan import (
    MAX_PROGRESS_BYTES,
    _dataset_digest,
    _pairs,
    read_recovery_plan,
)
from dsnnml.service.cnn_search_evidence import _regular_file
from dsnnml.training.hpo import _budget_check


def _progress(path):
    with _regular_file(path).open("rb") as stream:
        raw = stream.read(MAX_PROGRESS_BYTES + 1)
    if not 0 < len(raw) <= MAX_PROGRESS_BYTES:
        raise ValueError("Transformer recovery progress exceeds bounds")
    return raw


def preview_recovery(context, root, dataset_sha256, *, source_run_id, source_status,
                     charged_elapsed_seconds, cancellation_token=None):
    """Caller establishes Run authority and persisted charge independently.

    This synchronous internal function must gain process isolation before public
    exposure. Returned charge includes this invocation, not a persisted debit.
    """
    started = time.monotonic()
    root = Path(root)
    candidates = plan_anomaly_search(context)
    identity = search_identity(context, dataset_sha256, candidates)
    path = root / "progress.json"
    raw = _progress(path)
    plan = read_recovery_plan(path, identity, source_run_id=source_run_id, source_status=source_status,
        charged_elapsed_seconds=charged_elapsed_seconds, cancellation_token=cancellation_token)
    total = context.parameters["hpo"]["timeout_seconds"]
    remaining = total - charged_elapsed_seconds - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError("Transformer recovery preview exhausted budget")
    check = _budget_check(remaining, cancellation_token)
    state = json.loads(raw, object_pairs_hook=_pairs)
    if _progress(path) != raw:
        raise ValueError("Transformer progress changed during recovery preview")
    observations = []
    for action in plan["actions"]:
        check()
        number = action["trial"]
        parameters = candidates[number - 1]
        trial = replace(context, execution_fingerprint=trial_fingerprint(context.execution_fingerprint,
            dataset_sha256, number, parameters))
        if action["action"] == "start":
            # Unregistered candidate files cannot silently become a fresh fit.
            if (root / f"trial-{number:03d}").exists():
                raise ValueError("Transformer pending candidate has unexpected files")
            observations.append(dict(action))
        elif action["action"] == "verify_completed":
            observations.append(inspect_completed_candidate(trial, root, number, parameters,
                state["trials"][number - 1], dataset_sha256, check=check))
        else:
            observations.append(inspect_active_candidate(trial, root, number, parameters, dataset_sha256, check=check))
    # A later candidate inspection must not hide an earlier candidate mutation.
    for observation in observations:
        check()
        number = observation["trial"]
        if observation["action"] == "start":
            if (root / f"trial-{number:03d}").exists():
                raise ValueError("Transformer pending candidate changed during preview")
            continue
        trial = replace(context, execution_fingerprint=trial_fingerprint(context.execution_fingerprint,
            dataset_sha256, number, candidates[number - 1]))
        trial_checkpoint(root, number, trial, candidates[number - 1], expected=observation["checkpoint"],
                         require_completed=observation["action"] != "resume")
    if (_progress(path) != raw or _dataset_digest(root / "dataset.npz", check) != dataset_sha256
            or search_identity(context, dataset_sha256, candidates) != identity):
        raise ValueError("Transformer recovery source changed during preview")
    check()
    elapsed = time.monotonic() - started
    remaining = total - charged_elapsed_seconds - elapsed
    if remaining <= 0:
        raise TimeoutError("Transformer recovery preview exhausted budget")
    return {"source_run_id": source_run_id, "progress_sha256": hashlib.sha256(raw).hexdigest(),
            "search_identity": identity, "observations": observations,
            "prior_reserved_epochs": plan["prior_reserved_epochs"], "verification_seconds": elapsed,
            "charged_elapsed_seconds": charged_elapsed_seconds + elapsed, "remaining_seconds": remaining,
            "dataset_revalidated": True, "numerical_status": "verified", "recovery_authorized": False}
