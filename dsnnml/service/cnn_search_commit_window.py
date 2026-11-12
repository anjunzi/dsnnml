"""Bounded read-only candidate commit-window checks; never deserialize weights."""

import hashlib
import json
import math
from pathlib import Path

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record

MAX_TOTAL_CHECKPOINT_BYTES = 512 * 1024 * 1024


def inspect_search_commit_window(attempt, state, elapsed_upper_bound):
    """Verify only journal-linked generations and preserve prepaid work.

    A newly committed pointer not linked by the sealed journal is rejected,
    never guessed as latest progress. Unreferenced payload files are not loaded.
    Remaining epochs include the existing partial-replay charge (zero or one).
    """
    attempt = Path(attempt).absolute()
    candidates = plan_cnn_search(state["parameters"])
    expected_directories = {f"trial-{number:03d}" for number in range(1, len(candidates) + 1)}
    for count, entry in enumerate(attempt.iterdir(), 1):
        if count > 64 or entry.name.startswith("trial-") and entry.name not in expected_directories:
            raise ValueError("HPO attempt contains unplanned candidates or too many entries")
    records = state.get("trials")
    partial = state.get("active_checkpoint")
    reserved = state.get("reserved_epochs")
    if (not isinstance(records, list) or len(records) > len(candidates) or "active_checkpoint" not in state
            or type(reserved) is not int or not 0 <= reserved <= 256
            or type(elapsed_upper_bound) not in (int, float) or not math.isfinite(elapsed_upper_bound)
            or elapsed_upper_bound < 0):
        raise ValueError("invalid HPO commit-window ledger")
    linked = {}
    for number, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError("invalid HPO completed candidate")
        validate_trial_record(record, number, candidates[number - 1],
                              require_parameter_count="multi_objective" in state["parameters"]["hpo"])
        linked[number] = record
    active_number = len(records) + 1
    if partial is not None:
        if (not isinstance(partial, dict) or type(partial.get("trial")) is not int
                or partial["trial"] != active_number or active_number > len(candidates)
                or partial.get("parameters") != candidates[active_number - 1]
                or type(state.get("active_trial")) is not int or state["active_trial"] != active_number):
            raise ValueError("HPO active candidate differs from plan")
        linked[active_number] = partial
    minimum_reserved = sum(p.get("epochs", 20) for p in candidates[:len(linked)])
    if state.get("phase") == "trial_running" and partial is None:
        if (active_number > len(candidates) or type(state.get("active_trial")) is not int
                or state["active_trial"] != active_number):
            raise ValueError("HPO running candidate has no valid plan position")
        minimum_reserved += candidates[active_number - 1].get("epochs", 20)
    if reserved < minimum_reserved:
        raise ValueError("HPO ledger undercounts prepaid candidates")
    snapshots, remaining_bytes = {}, MAX_TOTAL_CHECKPOINT_BYTES
    stem = hashlib.sha256(("CNNFieldEncoder\0" + state["node_id"]).encode()).hexdigest()[:20]
    for number, parameters in enumerate(candidates, 1):
        directory = attempt / f"trial-{number:03d}" / "checkpoints/in_progress"
        if directory.exists():
            if directory.resolve(strict=True) != directory:
                raise ValueError("redirected HPO checkpoint directory")
            for count, entry in enumerate(directory.iterdir(), 1):
                if count > 128:
                    raise ValueError("HPO checkpoint directory exceeds entry bound")
                if entry.name.endswith("-resume.json") and (number not in linked or entry.name != stem + "-resume.json"):
                    raise ValueError("HPO checkpoint pointer is not linked to sealed journal")
        if number not in linked:
            continue
        pointer = linked[number].get("checkpoint_pointer")
        if not isinstance(pointer, dict) or not isinstance(pointer.get("manifest"), dict):
            raise ValueError("HPO linked checkpoint manifest is missing")
        size = pointer["manifest"].get("size_bytes")
        if type(size) is not int or size <= 0 or size > remaining_bytes:
            raise ValueError("HPO aggregate checkpoint byte budget exceeded or invalid")
        remaining_bytes -= size
        fingerprint = hashlib.sha256(json.dumps({"contract": "cnn-search-v1", "parent": state["execution_fingerprint"],
            "parameters": parameters, "trial": number - 1}, sort_keys=True).encode()).hexdigest()
        manifest = pointer["manifest"]
        # Existing checkpoint manifests intentionally have no Run ID: copies
        # retain their fingerprint. Ownership comes from the sealed journal,
        # owned attempt path and surrounding authoritative Run observation.
        if manifest.get("execution_fingerprint") != fingerprint:
            raise ValueError("HPO candidate checkpoint execution identity differs")
        snapshots[number] = checkpoint_snapshot(attempt, number, "CNNFieldEncoder", state["node_id"],
            parameters.get("epochs", 20), expected=pointer, require_completed=number <= len(records))
    replay = int(partial is not None and snapshots[active_number]["manifest"]["completed_epoch"]
                 < candidates[active_number - 1].get("epochs", 20))
    first_new = len(records) + int(partial is not None)
    additional = replay + sum(p.get("epochs", 20) for p in candidates[first_new:])
    seconds = state["parameters"]["hpo"]["timeout_seconds"] - elapsed_upper_bound
    if seconds <= 0 or reserved + additional > 256:
        raise ValueError("HPO cumulative time or epoch budget exhausted")
    return dict(checkpoint_window_status="verified", recovery_authorized=False,
        completed_trials=len(records), active_trial=active_number if partial is not None else None,
        replay_reserved_epochs=replay, reserved_epochs=reserved, additional_reserved_epochs=additional,
        planned_total_reserved_epochs=reserved + additional, remaining_seconds=seconds,
        checkpoint_bytes=MAX_TOTAL_CHECKPOINT_BYTES - remaining_bytes,
        checkpoint_manifest_sha256={str(k): v["sha256"] for k, v in snapshots.items()},
        pending_checks=["search_identity", "numerical_restore", "retry_reservation_and_execution_recheck"])
