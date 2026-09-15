"""Parent-observed HPO exit evidence; deliberately NOT recovery authorization."""

import hashlib
import json
import math
import os
import re


def record_abnormal_exit(request, elapsed_seconds, exitcode):
    """Called only after joining an owned worker that returned no response.

    The caller must have observed an absent HPO directory before spawning it.
    Elapsed time starts before spawn and ends after exit observation, so it is
    a conservative bound including process startup, not exact training time.
    A truncated/existing receipt is not overwritten and cannot grant recovery.
    """
    if type(exitcode) is not int or exitcode == 0:
        return None
    if type(elapsed_seconds) not in (int, float) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("invalid supervised HPO elapsed time")
    envelope = request.envelope
    if envelope.component != "CNNFieldEncoder" or not isinstance(envelope.parameters.get("hpo"), dict):
        return None
    root = request.runtime.local_workspace() / "hpo"
    if not root.exists():
        return None
    if root.resolve() != root.absolute():
        raise ValueError("supervised HPO root is redirected")
    attempts = []
    for entry in root.iterdir():
        attempts.append(entry)
        if len(attempts) > 1:
            raise ValueError("supervised HPO attempt is ambiguous")
    if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
        raise ValueError("invalid supervised HPO attempt")
    attempt = attempts[0]
    pointer = attempt / "search-state.json"
    if pointer.resolve(strict=True) != pointer.absolute():
        raise ValueError("supervised HPO journal is redirected")
    with pointer.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("supervised HPO journal exceeds bound")
    state = json.loads(raw)
    if (not isinstance(state, dict) or state.get("schema_version") != "1.2"
            or state.get("kind") != "cnn_search_progress"
            or state.get("run_id") != request.runtime.run_id
            or state.get("node_id") != envelope.node_id
            or state.get("execution_fingerprint") != envelope.execution_fingerprint
            or state.get("parameters") != envelope.parameters):
        raise ValueError("supervised HPO journal identity mismatch")
    if state.get("phase") in {"failed", "canceled", "completed"}:
        return None
    observed = state.get("elapsed_seconds_observed")
    if (type(observed) not in (int, float) or not math.isfinite(observed)
            or not 0 <= observed <= elapsed_seconds):
        raise ValueError("supervised HPO time does not bound journal time")
    receipt = {
        "schema_version": "1.0", "kind": "cnn_search_supervised_exit",
        "request_id": request.request_id, "run_id": request.runtime.run_id,
        "node_id": envelope.node_id, "execution_fingerprint": envelope.execution_fingerprint,
        "attempt": attempt.name, "exitcode": exitcode,
        "elapsed_seconds_upper_bound": elapsed_seconds,
        "journal_sha256": hashlib.sha256(raw).hexdigest(), "journal_size_bytes": len(raw),
        "journal_phase": state.get("phase"), "recovery_authorized": False,
        "scope": "owned_node_process_exit_without_response",
    }
    target = attempt / "supervised-exit.json"
    # Exclusive creation prevents replacing another observation. Partial writes
    # remain visibly invalid; no consumer is permitted to infer authorization.
    with target.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return target
