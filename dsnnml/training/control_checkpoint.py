"""Strict JSON control snapshot, not provenance, policy approval or file IO.

Embed these bytes in the same trusted training checkpoint as optimizer state.
The authoritative caller supplies expected source identity, original plan and
completed epoch; a self-consistent snapshot alone never authorizes recovery.
"""

import json
import re
from dataclasses import asdict

from dsnnml.training.parameter_control import LearningRateControl, _real

MAX_BYTES = 8192
_IDENTITY = {"run_id", "node_id", "candidate_id", "policy_id", "policy_version", "policy_sha256"}
_MUTABLE = {"current", "last_epoch", "stopped"}


def _identity(value):
    if (not isinstance(value, dict) or set(value) != _IDENTITY
            or any(type(v) is not str or not v or v != v.strip() or len(v) > 128 for v in value.values())
            or re.fullmatch("[0-9a-f]{64}", value["policy_sha256"]) is None):
        raise ValueError("invalid control checkpoint identity")
    return dict(value)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate control checkpoint key")
        result[key] = value
    return result


def encode_control_checkpoint(state, initial, identity, *, completed_epoch):
    """Return bounded UTF-8 bytes after the same checks used during restore."""
    if not isinstance(state, LearningRateControl) or not isinstance(initial, LearningRateControl):
        raise ValueError("control state and initial plan must be LearningRateControl")
    raw = json.dumps({"schema_version": "1.0", "identity": _identity(identity),
        "initial": asdict(initial), "state": asdict(state), "completed_epoch": completed_epoch},
        allow_nan=False, sort_keys=True).encode("utf-8")
    restore_control_checkpoint(raw, initial, identity, completed_epoch=completed_epoch)
    return raw


def restore_control_checkpoint(raw, initial, identity, *, completed_epoch):
    """Restore only against independently established source/optimizer facts."""
    expected_identity = _identity(identity)
    if not isinstance(initial, LearningRateControl) or initial.last_epoch != 0 or initial.stopped:
        raise ValueError("original control plan must be an initial state")
    if type(completed_epoch) is not int or not 0 <= completed_epoch <= initial.epochs:
        raise ValueError("invalid authoritative completed epoch")
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("control checkpoint exceeds byte limit")
    try:
        payload = json.loads(raw, object_pairs_hook=_pairs)
        if (not isinstance(payload, dict) or set(payload) != {
                "schema_version", "identity", "initial", "state", "completed_epoch"}
                or payload["schema_version"] != "1.0" or _identity(payload["identity"]) != expected_identity
                or type(payload["completed_epoch"]) is not int or payload["completed_epoch"] != completed_epoch):
            raise ValueError("control checkpoint identity or epoch differs")
        baseline = asdict(initial)
        if not isinstance(payload["initial"], dict) or set(payload["initial"]) != set(baseline):
            raise ValueError("control initial plan fields differ")
        stored_initial = LearningRateControl(**payload["initial"])
        if stored_initial != initial:
            raise ValueError("control initial plan differs")
        if not isinstance(payload["state"], dict) or set(payload["state"]) != set(baseline):
            raise ValueError("control state fields differ")
        state = LearningRateControl(**payload["state"])
        if any(asdict(state)[key] != baseline[key] for key in set(baseline) - _MUTABLE):
            raise ValueError("control configuration changed")
        if (state.last_epoch > completed_epoch or state.stopped and state.fallback != "stop"
                or state.last_epoch == 0 and (state.current != initial.current or state.stopped)):
            raise ValueError("control state is inconsistent with checkpoint progress")
        # Snapshots are committed AFTER the scheduled epoch decision, never in
        # the interval between a weight update and its mandatory control step.
        boundary = min(completed_epoch, initial.epochs - 1)
        due = ((boundary - initial.warmup) // initial.interval) if boundary >= initial.warmup else 0
        latest = initial.warmup + due * initial.interval if due > 0 else 0
        if state.last_epoch != latest or state.stopped and completed_epoch != state.last_epoch:
            raise ValueError("control decision is missing or training advanced after stop")
        return state
    except (TypeError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid control checkpoint structure") from error


def restore_control_training_state(checkpoint, initial, identity):
    """Cross-check an already trusted, decoded training payload; never load IO.

    This does not validate optimizer tensor state or authorize Run ancestry.
    Existing model-specific restore validation must still run before training.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError("training checkpoint must be a dictionary")
    snapshot = checkpoint.get("control_snapshot")
    if type(snapshot) is not str or not 0 < len(snapshot) <= MAX_BYTES:
        raise ValueError("training control snapshot must be bounded UTF-8 text")
    try:
        raw = snapshot.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("invalid training control snapshot text") from error
    state = restore_control_checkpoint(raw, initial, identity,
                                       completed_epoch=checkpoint.get("completed_epoch"))
    if state.stopped:
        raise ValueError("stopped control state cannot resume weight updates")
    optimizer = checkpoint.get("optimizer_state_dict")
    groups = optimizer.get("param_groups") if isinstance(optimizer, dict) else None
    if not isinstance(groups, list) or not 1 <= len(groups) <= 64:
        raise ValueError("control requires bounded optimizer parameter groups")
    for group in groups:
        rate = group.get("lr") if isinstance(group, dict) else None
        if not _real(rate) or rate != state.current:
            raise ValueError("optimizer learning rate differs from control state")
    return state
