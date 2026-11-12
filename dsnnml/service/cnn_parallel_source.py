"""Read-only parallel evidence audit; no provenance or resume authorization."""

import hashlib
import json
import math
from pathlib import Path

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_parallel_journal import recovery_charges, validate_worker_exits
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record


def inspect_parallel_source(attempt, source_context, cancellation_token=None, *, expected_identity=None,
                            supervised_exit=None):
    """Check an immutable, stopped source against its caller-supplied context.

    Caller must separately establish direct Run lineage and process termination.
    No torch load, copied checkpoint, destination journal or training is created.
    Returned bytes digest pins this observation, not trust in its origin.
    """
    attempt = Path(attempt).absolute()
    path = attempt / "parallel-search-state.json"
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError("parallel source journal is redirected or missing")
    def read():
        with path.open("rb") as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("parallel source exceeds 2MiB")
        return raw
    raw = read()
    hard_exit_verified = False
    if supervised_exit is not None and supervised_exit.get("kind") == "cnn_parallel_hard_exit":
        from dsnnml.service.cnn_parallel_supervision import inspect_parallel_failure
        from dsnnml.service.node_runner import NodeExecutionRequest

        if source_context.envelope is None:
            raise ValueError("parallel hard exit requires authoritative execution envelope")
        request = NodeExecutionRequest(request_id=source_context.request_id, envelope=source_context.envelope,
            runtime=source_context.runtime)
        verified = inspect_parallel_failure(request, attempt)
        if verified != supervised_exit or verified["journal_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("parallel hard-exit observation differs from journal")
        hard_exit_verified = True
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate parallel source JSON key")
            result[key] = value
        return result
    try:
        state = json.loads(raw, object_pairs_hook=object_pairs)
        json.dumps(state, allow_nan=False)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid parallel source JSON") from exc
    context = source_context
    expected = {"schema_version": "1.3", "kind": "cnn_parallel_search_progress",
        "run_id": context.runtime.run_id, "node_id": context.node_id,
        "execution_fingerprint": context.execution_fingerprint, "parameters": context.parameters,
        "inputs": {name: ref.to_dict() for name, ref in context.inputs.items()}, "device": context.runtime.device}
    fields = set(expected) | {"max_workers", "reserved_epochs", "recovery_ready", "search_resume_supported",
                              "phase", "elapsed_seconds", "candidates", "search_identity",
                              "inherited_budget", "attempt_elapsed_seconds", "worker_exits"}
    if (not isinstance(state, dict) or set(state) != fields
            or any(state[key] != value for key, value in expected.items())
            or state["recovery_ready"] is not False or state["search_resume_supported"] is not False):
        raise ValueError("parallel source identity or schema mismatch")
    identity = state["search_identity"]
    if identity is not None and (not isinstance(identity, dict) or not identity):
        raise ValueError("invalid parallel source search identity")
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("parallel source data/environment identity mismatch")
    phases = {"failed", "canceled", "evaluated", "delivered"}
    if hard_exit_verified:
        phases.update({"running", "delivering"})
    if state["phase"] not in phases:
        raise ValueError("parallel source is not terminal")
    if type(state["max_workers"]) is not int or not 1 <= state["max_workers"] <= 2:
        raise ValueError("invalid parallel source concurrency")
    elapsed = state["elapsed_seconds"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid parallel source elapsed budget")
    candidates = plan_cnn_search(context.parameters)
    if state["worker_exits"] is not None:
        validate_worker_exits(state["worker_exits"], len(candidates))
    budget = state["inherited_budget"]
    charges = recovery_charges(budget, candidates)
    observed = state["attempt_elapsed_seconds"]
    prior_elapsed = (budget or {}).get("prior_elapsed_seconds", 0.)
    if (type(observed) not in (int, float) or not math.isfinite(observed) or observed < 0
            or elapsed != prior_elapsed + observed):
        raise ValueError("parallel elapsed ledger mismatch")
    if budget is not None and budget["source_run_id"] == state["run_id"]:
        raise ValueError("parallel inherited source cannot be self")
    items = state["candidates"]
    if not isinstance(items, list) or len(items) != len(candidates):
        raise ValueError("parallel source candidate count mismatch")
    if hard_exit_verified:
        # Only an in-memory effective view: the sealed raw journal stays intact.
        for observation in supervised_exit["commit_window"]["observations"]:
            item = items[observation["trial"] - 1]
            if item.get("status") != "reserved":
                raise ValueError("parallel supervised checkpoint is not reserved")
            item["checkpoint_pointer"] = observation["checkpoint_pointer"]
    reserved, active = (budget or {}).get("prior_reserved_epochs", 0), 0
    for index, (item, parameters) in enumerate(zip(items, candidates)):
        number = index + 1
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("parallel_source_audit")
        fingerprint = hashlib.sha256(json.dumps({"contract": "cnn-search-v1",
            "parent": context.execution_fingerprint, "parameters": parameters, "trial": index},
            sort_keys=True).encode()).hexdigest()
        if (not isinstance(item, dict) or set(item) != {"trial", "parameters", "status",
                "execution_fingerprint", "checkpoint_pointer", "record"}
                or type(item["trial"]) is not int or item["trial"] != number
                or item["parameters"] != parameters or item["execution_fingerprint"] != fingerprint
                or item["status"] not in ("pending", "reserved", "completed")):
            raise ValueError("parallel source candidate identity mismatch")
        status, pointer = item["status"], item["checkpoint_pointer"]
        if status != "pending":
            reserved += charges[index]
        active += int(status == "reserved")
        if status == "completed":
            if not isinstance(item["record"], dict) or not isinstance(pointer, dict):
                raise ValueError("parallel completed candidate lacks evidence")
            validate_trial_record(item["record"], number, parameters,
                                  require_parameter_count="multi_objective" in context.parameters["hpo"])
        elif item["record"] is not None or (status == "pending" and pointer is not None):
            raise ValueError("parallel incomplete candidate has inconsistent evidence")
        if pointer is not None:
            if not isinstance(pointer, dict):
                raise ValueError("invalid parallel checkpoint pointer")
            snapshot = checkpoint_snapshot(attempt, number, context.component, context.node_id,
                parameters.get("epochs", 20), expected=pointer, require_completed=status == "completed",
                cancellation_token=cancellation_token)
            if snapshot["manifest"]["execution_fingerprint"] != fingerprint:
                raise ValueError("parallel checkpoint candidate identity mismatch")
        else:
            directory = attempt / f"trial-{number:03d}/checkpoints/in_progress"
            if directory.exists() and any(directory.iterdir()):
                raise ValueError("parallel source contains unrecorded checkpoint evidence")
    if (type(state["reserved_epochs"]) is not int or state["reserved_epochs"] != reserved
            or reserved > 256 or active > state["max_workers"] or (reserved and identity is None)):
        raise ValueError("parallel source reservation budget mismatch")
    if state["phase"] in ("evaluated", "delivered", "delivering") and any(item["status"] != "completed" for item in items):
        raise ValueError("parallel evaluated source has incomplete candidates")
    if read() != raw:
        raise ValueError("parallel source changed during audit")
    return {"state": state, "journal_sha256": hashlib.sha256(raw).hexdigest(),
            "hard_exit_verified": hard_exit_verified, "resume_authorized": False}
