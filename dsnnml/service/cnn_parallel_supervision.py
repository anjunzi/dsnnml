"""Outer supervisor evidence for reported failure or an owned hard exit.

Not a recovery grant. Unfinished checkpoint commit windows need further audit.
"""

import hashlib
import json
import math
import os
import re
from pathlib import Path

from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.cnn_search_supervision import validate_tree_observation


def _commit_window(request, attempt, state):
    from dsnnml.service.cnn_parallel_commit_window import observe_parallel_commit_window
    from dsnnml.service.node_runner import NodeExecutionContext

    envelope = request.envelope
    context = NodeExecutionContext(component=envelope.component, node_id=envelope.node_id,
        stage_id=envelope.stage_id, inputs=envelope.inputs, execution_fingerprint=envelope.execution_fingerprint,
        envelope=envelope, runtime=request.runtime, request_id=request.request_id)
    return observe_parallel_commit_window(attempt, context, state)


def _attempt(request):
    root = request.runtime.local_workspace() / "hpo"
    if not root.exists():
        return None
    if root.resolve(strict=True) != root.absolute():
        raise ValueError("parallel supervision root redirected")
    attempts = []
    for entry in root.iterdir():
        attempts.append(entry)
        if len(attempts) > 1:
            raise ValueError("parallel supervision attempt ambiguous")
    if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
        raise ValueError("parallel supervision attempt ambiguous")
    attempt = attempts[0]
    if attempt.resolve(strict=True) != attempt.absolute():
        raise ValueError("parallel supervision attempt redirected")
    return attempt


def _validate_state(request, raw, elapsed, *, hard_exit=False):
    state = json.loads(raw, object_pairs_hook=_object)
    envelope = request.envelope
    if (not isinstance(state, dict) or state.get("schema_version") != "1.3"
            or state.get("kind") != "cnn_parallel_search_progress"
            or state.get("phase") not in ({"running", "evaluated", "delivering", "delivered", "failed", "canceled"}
                                         if hard_exit else {"failed", "canceled"})
            or state.get("run_id") != request.runtime.run_id
            or state.get("node_id") != envelope.node_id
            or state.get("execution_fingerprint") != envelope.execution_fingerprint
            or state.get("parameters") != envelope.parameters
            or state.get("inputs") != {key: ref.to_dict() for key, ref in envelope.inputs.items()}
            or state.get("device") != "cpu" or request.runtime.device != "cpu"
            or envelope.component != "CNNFieldEncoder"
            or not isinstance(envelope.parameters.get("hpo"), dict)
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or type(state.get("attempt_elapsed_seconds")) not in (int, float)
            or not 0 <= state["attempt_elapsed_seconds"] <= elapsed):
        raise ValueError("parallel supervised failure identity/time mismatch")
    return state


def record_parallel_failure(request, elapsed_seconds, *, tree_observation, exitcode=0):
    """Caller joined its owned process and saw no HPO before starting it.

    Zero exit requires a validated failed response; nonzero exit requires an
    absent response. Neither path may infer ownership from a PID or Run state.

    Only a real empty owned Job is accepted. Exclusive writes never replace
    evidence, and partial files cannot be accepted by the reader.
    """
    attempt = _attempt(request)
    if attempt is None or not (attempt / "parallel-search-state.json").exists():
        return None
    if type(exitcode) is not int:
        raise ValueError("parallel supervisor requires an observed exitcode")
    hard_exit = exitcode != 0
    validate_tree_observation(tree_observation, exitcode, allow_success=not hard_exit)
    raw = _read(attempt / "parallel-search-state.json", 2 * 1024 * 1024)
    state = _validate_state(request, raw, elapsed_seconds, hard_exit=hard_exit)
    window = _commit_window(request, attempt, state) if hard_exit else None
    if hard_exit and (window != _commit_window(request, attempt, state)
            or _read(attempt / "parallel-search-state.json", 2 * 1024 * 1024) != raw):
        raise ValueError("parallel checkpoint window changed before sealing")
    original = request.to_json().encode("utf-8")
    if not 0 < len(original) <= 8 * 1024 * 1024:
        raise ValueError("parallel supervised request exceeds limit")
    receipt = dict(schema_version="1.1", commit_window=window,
        kind="cnn_parallel_hard_exit" if hard_exit else "cnn_parallel_reported_failure_exit",
        request_sha256=hashlib.sha256(original).hexdigest(), journal_sha256=hashlib.sha256(raw).hexdigest(),
        elapsed_seconds_upper_bound=elapsed_seconds, tree_observation=tree_observation,
        recovery_authorized=False)
    receipt_bytes = json.dumps(receipt, allow_nan=False).encode("utf-8")
    if len(receipt_bytes) > 2 * 1024 * 1024:
        raise ValueError("parallel supervisor receipt exceeds limit")
    for name, data in (("parallel-supervised-request.json", original),
            ("parallel-supervised-exit.json", receipt_bytes)):
        with (attempt / name).open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    return attempt / "parallel-supervised-exit.json"


def inspect_parallel_failure(request, attempt):
    """Bind supervisor evidence to an authoritative reconstructed request."""
    attempt = Path(attempt).absolute()
    if _attempt(request) != attempt:
        raise ValueError("parallel supervised attempt differs")
    def observe():
        return (_read(attempt / "parallel-supervised-request.json", 8 * 1024 * 1024),
                _read(attempt / "parallel-search-state.json", 2 * 1024 * 1024),
                _read(attempt / "parallel-supervised-exit.json", 2 * 1024 * 1024))
    original, raw, evidence = observe()
    receipt = json.loads(evidence, object_pairs_hook=_object)
    keys = {"schema_version", "kind", "request_sha256", "journal_sha256", "elapsed_seconds_upper_bound",
            "tree_observation", "recovery_authorized", "commit_window"}
    if (not isinstance(receipt, dict) or set(receipt) != keys or receipt["schema_version"] != "1.1"
            or receipt["kind"] not in {"cnn_parallel_reported_failure_exit", "cnn_parallel_hard_exit"}
            or receipt["recovery_authorized"] is not False
            or original != request.to_json().encode("utf-8")
            or receipt["request_sha256"] != hashlib.sha256(original).hexdigest()
            or receipt["journal_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("parallel supervisor evidence differs")
    tree = receipt["tree_observation"]
    hard_exit = receipt["kind"] == "cnn_parallel_hard_exit"
    exitcode = tree.get("exitcode") if isinstance(tree, dict) else None
    if (type(exitcode) is not int or (exitcode == 0) == hard_exit):
        raise ValueError("parallel supervisor exit scope differs")
    validate_tree_observation(tree, exitcode, allow_success=not hard_exit)
    state = _validate_state(request, raw, receipt["elapsed_seconds_upper_bound"], hard_exit=hard_exit)
    if receipt["commit_window"] != (_commit_window(request, attempt, state) if hard_exit else None):
        raise ValueError("parallel sealed checkpoint window differs")
    if observe() != (original, raw, evidence):
        raise ValueError("parallel supervision changed during observation")
    return {**receipt, "receipt_sha256": hashlib.sha256(evidence).hexdigest()}
