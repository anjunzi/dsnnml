"""Parent-observed HPO exit evidence; deliberately NOT recovery authorization."""

import hashlib
import json
import math
import os
import re


def record_abnormal_exit(request, elapsed_seconds, exitcode, *, tree_observation=None):
    """Called only after joining an owned worker that returned no response.

    The caller must have observed an absent HPO directory before spawning it.
    Elapsed time starts before spawn and ends after exit observation, so it is
    a conservative bound including process startup, not exact training time.
    A truncated/existing receipt is not overwritten and cannot grant recovery.
    """
    if type(exitcode) is not int or exitcode == 0:
        return None
    return _record_exit(request, elapsed_seconds, exitcode, tree_observation=tree_observation)


def validate_terminal_response(raw, request, phase):
    """Bind the actual worker response, not a reconstructed terminal status."""
    from dsnnml.service.cnn_search_exit_evidence import _object
    from dsnnml.service.node_runner import NodeExecutionResult

    if not isinstance(raw, bytes) or not 0 < len(raw) <= 16 * 1024 * 1024:
        raise ValueError("invalid supervised HPO terminal response size")
    response = json.loads(raw, object_pairs_hook=_object)
    if (not isinstance(response, dict) or response.get("schema_version") != "1.0"
            or response.get("request_id") != request.request_id
            or response.get("status") not in {"failed", "succeeded"}
            or phase != {"failed": "failed", "succeeded": "completed"}.get(response.get("status"))):
        raise ValueError("supervised HPO terminal response differs from journal")
    if response["status"] == "failed":
        if not isinstance(response.get("error"), str) or not response["error"]:
            raise ValueError("supervised HPO failure response lacks error")
    else:
        result = NodeExecutionResult.from_transport_dict(response.get("result"))
        if any(getattr(result, key) != getattr(request.envelope, key)
               for key in ("component", "node_id", "stage_id")):
            raise ValueError("supervised HPO completed result identity differs")
    return response["status"]


def record_reported_terminal(request, elapsed_seconds, raw_response, *, tree_observation):
    """Seal only a new owned execution after response validation and empty Job.

    No retrospective generation, no inference from the journal, and no Linux
    admission until that platform has its own owned-tree contract.
    """
    if tree_observation is None:
        return None
    if request.envelope.parameters.get("hpo", {}).get("workers", 1) != 1:
        return None
    validate_tree_observation(tree_observation, 0, allow_success=True)
    return _record_exit(request, elapsed_seconds, 0, tree_observation=tree_observation,
                        raw_response=raw_response)


def _record_exit(request, elapsed_seconds, exitcode, *, tree_observation, raw_response=None):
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
    if raw_response is not None:
        outcome = validate_terminal_response(raw_response, request, state.get("phase"))
    elif state.get("phase") in {"failed", "canceled", "completed"}:
        # New v1.3 is distinct from the old nonterminal v1.0/v1.1 contract.
        # A terminal journal alone still grants nothing: only the original
        # supervisor's owned empty Windows Job can settle this failed process.
        if (tree_observation is None or request.runtime.device != 'cpu'
                or envelope.parameters['hpo'].get('workers', 1) != 1):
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
    if tree_observation is not None:
        validate_tree_observation(tree_observation, exitcode, allow_success=raw_response is not None)
        raw_request = request.to_json().encode("utf-8")
        if not 0 < len(raw_request) <= 8 * 1024 * 1024:
            raise ValueError("supervised HPO request exceeds byte budget")
        # Written by the supervisor, not reconstructed from the child's journal.
        # A standalone snapshot without the final receipt is not evidence.
        with (attempt / "supervised-request.json").open("xb") as stream:
            stream.write(raw_request)
            stream.flush()
            os.fsync(stream.fileno())
        receipt.update(schema_version="1.1", tree_observation=dict(tree_observation),
            request_sha256=hashlib.sha256(raw_request).hexdigest(), request_size_bytes=len(raw_request))
        if raw_response is None and state.get('phase') in {'failed', 'canceled', 'completed'}:
            receipt.update(schema_version='1.3', scope='owned_node_process_terminal_without_response',
                           reported_outcome='unreported')
    if raw_response is not None:
        with (attempt / "supervised-response.json").open("xb") as stream:
            stream.write(raw_response)
            stream.flush()
            os.fsync(stream.fileno())
        receipt.update(schema_version="1.2", scope="owned_node_process_reported_terminal",
            reported_outcome=outcome, response_sha256=hashlib.sha256(raw_response).hexdigest(),
            response_size_bytes=len(raw_response))
    target = attempt / "supervised-exit.json"
    # Exclusive creation prevents replacing another observation. Partial writes
    # remain visibly invalid; no consumer is permitted to infer authorization.
    with target.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return target


def validate_tree_observation(value, exitcode, *, allow_success=False):
    """Validate a supervisor-produced record; not independently prove ownership."""
    if (not isinstance(value, dict) or set(value) != {"backend", "active_processes", "total_processes",
            "child_pid", "supervisor_pid", "exitcode"} or value.get("backend") != "windows_job_object"
            or type(value.get("active_processes")) is not int or value["active_processes"] != 0
            or any(type(value.get(k)) is not int or value[k] < 1
                   for k in ("total_processes", "child_pid", "supervisor_pid"))
            or value["child_pid"] == value["supervisor_pid"]
            or type(value.get("exitcode")) is not int or value["exitcode"] != exitcode
            or (exitcode == 0 and not allow_success)):
        raise ValueError("invalid supervised HPO tree observation")
