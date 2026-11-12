"""Read-only direct-source planning, not production Run authorization."""

import math
import re
from pathlib import Path

from dsnnml.service.cnn_parallel_execution import parallel_search_identity
from dsnnml.service.cnn_parallel_source import inspect_parallel_source


def plan_parallel_recovery(context, source_context, *, ancestor_contexts=None, supervised_sources=None, _visited=(),
                           _source_preview=False):
    """Audit a bounded direct retry chain without importing any files.

    Ancestor contexts come from the trusted caller, never reconstructed from
    untrusted journal parameters. Maximum 32 sources; caller must still verify
    authoritative Run ownership/status and stopped workers before execution.
    """
    source_id = (source_context.runtime.run_id if _source_preview
                 else context.runtime.metadata.get("resume_source_run_id"))
    if (not source_id or source_id != source_context.runtime.run_id
            or (source_id == context.runtime.run_id and not _source_preview)):
        raise ValueError("parallel recovery requires explicit different direct source Run")
    if source_id in _visited or len(_visited) >= 32:
        raise ValueError("parallel recovery lineage is cyclic or exceeds 32 sources")
    _visited = (*_visited, context.runtime.run_id)
    if context.runtime.device != "cpu" or source_context.runtime.device != "cpu":
        raise ValueError("parallel recovery requires cpu")
    root = source_context.runtime.local_workspace()
    if not _source_preview and root != context.runtime.sibling_workspace(source_id):
        raise ValueError("parallel recovery source workspace mismatch")
    search_root = root / "hpo"
    if search_root.resolve() != search_root.absolute() or not search_root.is_dir():
        raise ValueError("parallel recovery requires owned source hpo directory")
    attempts = []
    for entry in search_root.iterdir():
        attempts.append(entry)
        if len(attempts) > 1:
            raise ValueError("parallel recovery source attempts are ambiguous")
    if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
        raise ValueError("parallel recovery source attempt is invalid")
    identity = parallel_search_identity(context)
    if parallel_search_identity(source_context) != identity:
        raise ValueError("parallel recovery source data/environment mismatch")
    audit = inspect_parallel_source(attempts[0], source_context, context.cancellation_token,
        expected_identity=identity, supervised_exit=(supervised_sources or {}).get(source_id, {}).get("receipt"))
    state = audit["state"]
    if state["phase"] not in ("failed", "canceled") and not audit["hard_exit_verified"]:
        raise ValueError("parallel recovery requires failed or canceled source evidence")
    parent_id = source_context.runtime.metadata.get("resume_source_run_id")
    inherited = state["inherited_budget"]
    if parent_id:
        ancestors = ancestor_contexts or {}
        if parent_id not in ancestors or inherited is None or inherited["source_run_id"] != parent_id:
            raise ValueError("parallel recovery missing authoritative ancestor context or ledger")
        parent_plan = plan_parallel_recovery(source_context, ancestors[parent_id],
            ancestor_contexts=ancestors, supervised_sources=supervised_sources, _visited=_visited)
        for key in ("source_run_id", "source_journal_sha256", "prior_reserved_epochs", "prior_elapsed_seconds", "actions"):
            if inherited[key] != parent_plan[key]:
                raise ValueError("parallel inherited budget disagrees with ancestor evidence: " + key)
    elif inherited is not None:
        raise ValueError("parallel inherited ledger has no declared parent Run")
    elapsed = state["elapsed_seconds"]
    if supervised_sources is not None:
        # Supplied only by the service authority adapter. Pin each observation
        # to these exact bytes; never accept a naked caller-provided time.
        observation = supervised_sources.get(source_id, {})
        receipt = observation.get("receipt", {})
        upper = receipt.get("elapsed_seconds_upper_bound")
        if (observation.get("journal_sha256") != audit["journal_sha256"]
                or receipt.get("journal_sha256") != audit["journal_sha256"]
                or type(upper) not in (int, float) or not math.isfinite(upper)
                or upper < state["attempt_elapsed_seconds"]):
            raise ValueError("parallel supervised budget evidence missing or inconsistent")
        elapsed = (inherited["prior_elapsed_seconds"] if inherited is not None else 0.) + upper
        if not math.isfinite(elapsed):
            raise ValueError("parallel supervised cumulative time is not finite")
    remaining = context.parameters["hpo"]["timeout_seconds"] - elapsed
    if remaining <= 0:
        raise TimeoutError("parallel recovery source time budget exhausted")
    actions, additional = [], 0
    for candidate in state["candidates"]:
        pointer = candidate["checkpoint_pointer"]
        if candidate["status"] == "pending":
            if inherited is not None and inherited["actions"][candidate["trial"] - 1]["action"] != "start":
                raise ValueError("parallel inherited candidate was not imported; refusing fresh fallback")
            action, charge, progress = "start", candidate["parameters"].get("epochs", 20), None
        elif candidate["status"] == "completed":
            action, charge, progress = "reuse", 0, None
        else:
            if pointer is None:
                raise ValueError("parallel reserved candidate has no recorded progress; refusing fresh fallback")
            manifest = pointer["manifest"]
            progress = [manifest["completed_epoch"], manifest.get("completed_batches", 0)]
            action = "resume"
            charge = int(progress[0] < candidate["parameters"].get("epochs", 20))
        additional += charge
        actions.append({"trial": candidate["trial"], "action": action,
                        "additional_reserved_epochs": charge, "required_progress": progress})
    projected = state["reserved_epochs"] + additional
    if projected > 256:
        raise TimeoutError("parallel cumulative replay epoch budget exhausted")
    return {"source_run_id": source_id, "source_attempt": str(Path(attempts[0])),
        "source_journal_sha256": audit["journal_sha256"], "search_identity": identity,
        "prior_elapsed_seconds": elapsed, "remaining_seconds": remaining,
        "prior_reserved_epochs": state["reserved_epochs"], "projected_reserved_epochs": projected,
        "actions": actions, "source_candidates": state["candidates"], "resume_authorized": False}


def prepare_parallel_service_recovery(repository, jobs_root, child_id, *, active_context=None):
    """Read-only service plan; tensor validation and execution admission remain."""
    from dsnnml.service.cnn_parallel_authority import inspect_parallel_stopped_sources

    authority = inspect_parallel_stopped_sources(repository, jobs_root, child_id, active_context=active_context)
    contexts = authority["contexts"]
    context = contexts[child_id]
    source = contexts[context.runtime.metadata["resume_source_run_id"]]
    plan = plan_parallel_recovery(context, source, ancestor_contexts=contexts,
        supervised_sources=authority["sources"])
    authority["recheck"]()
    return {**authority, "plan": plan,
            "pending_checks": ["checkpoint_payload", "retry_execution_admission"]}


def prepare_parallel_retry_admission(repository, jobs_root, source_id, order):
    """Preview the failed source before reserving any child, without fake Runs.

    Returned records are for transactional compare-and-swap at reservation;
    this observation alone never grants recovery or starts a worker.
    """
    from dsnnml.service.cnn_parallel_authority import inspect_parallel_stopped_sources

    authority = inspect_parallel_stopped_sources(repository, jobs_root, source_id, source_only=True)
    if authority["records"][0]["order"] != order:
        raise ValueError("parallel retry admission order differs from authority")
    context = authority["contexts"][source_id]
    plan = plan_parallel_recovery(context, context, ancestor_contexts=authority["contexts"],
        supervised_sources=authority["sources"], _source_preview=True)
    authority["recheck"]()
    return {**authority, "plan": plan,
            "pending_checks": ["checkpoint_payload", "transactional_retry_reservation", "execution_recheck"]}
