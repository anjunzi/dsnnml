"""Internal paid-preview to transactional retry admission; never dispatches."""

import hashlib
import json
import time
from copy import deepcopy

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.anomaly_preview_budget import budgeted_anomaly_preview


def execute_transformer_node(context):
    """Production node dispatcher; preserve ordinary Transformer execution.

    Search retries require the service-owned supervisor/settlement adapter,
    never an ordinary node call that would skip persistent settlement.
    """
    if "hpo" not in context.parameters:
        from dsnnml.service.anomaly_execution import execute_transformer_anomaly
        return execute_transformer_anomaly(context)
    if context.runtime is not None and context.runtime.metadata.get("resume_source_run_id"):
        raise ValueError("Transformer search retry requires service-owned supervised recovery")
    from dsnnml.service.anomaly_search_execution import execute_anomaly_search
    return execute_anomaly_search(context)


def reserve_anomaly_retry(repository, jobs_root, source_id, initial_run):
    """Create pending retry or replay its immutable request without recharging.

    Source/workspace checks and actual numerical preview are mandatory for a
    new Run. An idempotent read of an existing Run does not authorize dispatch.
    """
    initial_run = deepcopy(initial_run)
    if (not isinstance(initial_run, dict) or initial_run.get("source_job_id") != source_id
            or not repository._valid_id(initial_run.get("job_id", ""))):
        raise ValueError("Transformer retry request identity differs")
    existing = repository.get_run_with_order(initial_run["job_id"])
    if existing is not None:
        claim = existing["run"].get("anomaly_search_recovery")
        if not isinstance(claim, dict) or claim.get("source_run_id") != source_id:
            raise ValueError("existing Run is not this Transformer recovery")
        source = repository.get_run_with_order(source_id)
        proof = {"budget": claim["preview_budget"], "source_progress_sha256": claim["source_progress_sha256"],
                 "search_identity_sha256": claim["search_identity_sha256"]}
        run, replayed = repository.reserve_retry(source=source, initial_run=initial_run, anomaly_recovery=proof)
        return {"run": run, "replayed": replayed, "dispatch_authorized": False}
    observation = budgeted_anomaly_preview(repository, jobs_root, source_id)
    observation["recheck"]()
    preview = observation["preview"]
    proof = {"budget": observation["budget"], "source_progress_sha256": preview["progress_sha256"],
             "search_identity_sha256": preview["search_identity"]["sha256"]}
    run, replayed = repository.reserve_retry(source=observation["records"][0], initial_run=initial_run,
        authority_observations=tuple(observation["records"][1:]), anomaly_recovery=proof)
    return {"run": run, "replayed": replayed, "dispatch_authorized": False}


def execute_reserved_anomaly_recovery(repository, jobs_root, context):
    """Execute an already-running, reserved retry; never release its root lease.

    The supervisor must settle ownership only after observing worker exit.
    This internal adapter is not a public dispatch or recovery-proof API.
    """
    from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD, recovery_claim
    from dsnnml.service.anomaly_search_authority import inspect_anomaly_stopped_sources
    from dsnnml.service.anomaly_search_evidence import search_identity
    from dsnnml.service.anomaly_search_execution import execute_anomaly_search
    from dsnnml.service.anomaly_search_plan import plan_anomaly_search
    from dsnnml.service.anomaly_search_preview import _progress

    started = time.monotonic()
    if context.runtime is None:
        raise ValueError("Transformer recovery requires authoritative runtime")
    authority = inspect_anomaly_stopped_sources(repository, jobs_root, context.runtime.run_id,
                                               active_context=context)
    child, source = authority["records"][:2]
    root = authority["records"][-1]["run"]
    claim = child["run"].get("anomaly_search_recovery")
    if not isinstance(claim, dict):
        raise ValueError("Transformer recovery reservation missing")
    proof = {"budget": claim.get("preview_budget"),
             "source_progress_sha256": claim.get("source_progress_sha256"),
             "search_identity_sha256": claim.get("search_identity_sha256")}
    expected = recovery_claim(source, child["run"], proof)
    if claim != expected or root.get(EXECUTION_FIELD) != claim or root.get(FIELD) != claim["preview_budget"]:
        raise ValueError("Transformer recovery reservation differs from root authority")
    source_id = source["run"]["job_id"]
    source_root = authority["contexts"][source_id].runtime.local_workspace() / "anomaly-search"
    evidence = authority["sources"][source_id]
    raw = _progress(source_root / "progress.json")
    state = json.loads(raw)
    identity = search_identity(context, state["dataset_sha256"], plan_anomaly_search(context))
    if (hashlib.sha256(raw).hexdigest() != claim["source_progress_sha256"]
            or evidence["receipt"]["journal_sha256"] != claim["source_progress_sha256"]
            or identity["sha256"] != claim["search_identity_sha256"]
            or claim["charged_seconds"] < evidence["charged_elapsed_seconds"]):
        raise ValueError("Transformer recovery preview no longer matches execution")
    def recheck():
        authority["recheck"]()
        if search_identity(context, state["dataset_sha256"], plan_anomaly_search(context)) != identity:
            raise ValueError("Transformer implementation changed during recovery")
    recheck()
    charged = claim["charged_seconds"] + time.monotonic() - started
    if charged >= context.parameters["hpo"]["timeout_seconds"]:
        raise TimeoutError("Transformer recovery admission exhausted budget")
    return execute_anomaly_search(context, _authority_check=recheck, _recovery={
        "source_root": source_root, "dataset_sha256": state["dataset_sha256"],
        "source_run_id": source_id, "source_status": "failed", "charged_elapsed_seconds": charged})


def _reserved_worker(context):
    """Picklable worker entry; database access is strictly read-only here."""
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    jobs_root = context.runtime.local_workspace().parent
    return execute_reserved_anomaly_recovery(ReadOnlyRunRepository(jobs_root / "control_plane.sqlite3"), jobs_root, context)


def execute_supervised_anomaly_new(repository, jobs_root, context, *, observer=None):
    """Run an authoritative new search with a bounded owned worker."""
    from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor
    if context.runtime is None:
        raise ValueError("Transformer search requires runtime")
    authority = reconstruct_anomaly_search_contexts(repository, jobs_root, context.runtime.run_id,
                                                   active_context=context, root_execution=True)
    authority["recheck"]()
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(context.component, execute_transformer_node))
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    return NodeProcessExecutor(timeout_seconds=context.parameters["hpo"]["timeout_seconds"],
        require_parent_death_containment=True).execute(registry, request, observer=observer,
                                                       cancellation_token=context.cancellation_token)


def execute_supervised_anomaly_recovery(repository, jobs_root, context, *, observer=None):
    """Internal service orchestration; settle only reported, supervised exits.

    Does not enqueue Runs or change their status. Caller must retain running
    status until this returns/raises. Unknown exits and missing evidence retain
    the root fence; they are not treated as ordinary completed failures.
    """
    from dsnnml.service.anomaly_preview_budget import settle_recovery_exit
    from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionError,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor

    if context.runtime is None:
        raise ValueError("Transformer supervised recovery requires runtime")
    authority = reconstruct_anomaly_search_contexts(repository, jobs_root, context.runtime.run_id, active_context=context)
    run = authority["records"][0]["run"]
    claim = run.get("anomaly_search_recovery")
    if (not isinstance(claim, dict) or run.get("anomaly_search_recovery_settlement") is not None
            or authority["records"][-1]["run"].get("transformer_search_recovery_reservation") != claim):
        raise ValueError("Transformer supervised recovery is not exclusively reserved")
    remaining = context.parameters["hpo"]["timeout_seconds"] - claim["charged_seconds"]
    if remaining <= 0:
        raise TimeoutError("Transformer supervised recovery budget exhausted")
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(context.component, _reserved_worker))
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    executor = NodeProcessExecutor(timeout_seconds=remaining, require_parent_death_containment=True)
    authority["recheck"]()
    def before_start():
        from dsnnml.service.anomaly_search_dispatch import transition_node_start
        authority["recheck"]()
        if not transition_node_start(repository, context.runtime.run_id, start=True):
            raise ValueError("Transformer node start permission already consumed or closed")
    try:
        result = executor.execute(registry, request, observer=observer, cancellation_token=context.cancellation_token,
                                  before_process_start=before_start)
    except (CancellationRequested, NodeExecutionError) as original:
        try:
            from dsnnml.service.anomaly_search_dispatch import transition_node_start
            if not transition_node_start(repository, context.runtime.run_id, start=False):
                settle_recovery_exit(repository, jobs_root, context.runtime.run_id,
                                     outcome="canceled" if isinstance(original, CancellationRequested) else "failed")
        except Exception as settlement_error:
            # Python 3.8 has no add_note(). Preserve the original exception type
            # and message for Run status, and expose settlement failure as cause.
            import logging
            logging.getLogger(__name__).exception(
                "Transformer recovery settlement failed for %s; original execution error: %s",
                context.runtime.run_id, original)
            raise original from settlement_error
        raise
    settle_recovery_exit(repository, jobs_root, context.runtime.run_id, outcome="succeeded")
    return result
