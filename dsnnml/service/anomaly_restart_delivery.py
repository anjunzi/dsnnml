"""Verified search delivery finalization without executing a model."""

import uuid

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD, settle_recovery_exit
from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
from dsnnml.service.anomaly_search_supervision import inspect_anomaly_delivery
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.runner import JobContext


def inspect_root_cancellation(manager, observed):
    """Prove a fresh root's cancellation without creating a retry ledger."""
    from dsnnml.service.anomaly_search_supervision import inspect_anomaly_cancellation
    if (observed.get("status") != "canceling" or observed.get("source_job_id")
            or observed.get("anomaly_search_recovery") or observed.get(FIELD) is not None
            or observed.get(EXECUTION_FIELD) is not None):
        raise ValueError("Transformer cancellation is not an unreserved fresh root")
    identifier = observed["job_id"]
    authority = reconstruct_anomaly_search_contexts(manager._orders, manager.jobs_dir, identifier,
                                                    root_execution=True, allow_canceling=True)
    if authority["records"][0]["run"] != observed:
        raise ValueError("Transformer root cancellation observation changed")
    context = authority["contexts"][identifier]
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    receipt = inspect_anomaly_cancellation(request)
    authority["recheck"]()
    if inspect_anomaly_cancellation(request) != receipt:
        raise ValueError("Transformer root cancellation evidence changed")
    return dict(schema_version="1.0", receipt_sha256=receipt["receipt_sha256"],
                elapsed_seconds_upper_bound=receipt["elapsed_seconds_upper_bound"])


def reconcile_success(manager, observed, *, finished_at):
    if observed.get("status") != "running":
        return None
    repo, identifier = manager._orders, observed["job_id"]
    root_execution = not observed.get("source_job_id")
    if root_execution:
        record = repo.get_run_with_order(identifier)
        # A durable Run can lack its order. It has no search-delivery authority;
        # leave it to generic orphan failure handling, never invent a success.
        order = record.get("order") if record else None
        if not isinstance(order, dict):
            return None
        nodes = order.get("recipe_snapshot", {}).get("nodes", [])
        if (len(nodes) != 1 or nodes[0].get("component") != "TransformerAnomalyDetector"
                or "hpo" not in nodes[0].get("parameters", {})):
            return None
        if observed.get(EXECUTION_FIELD) is not None or observed.get(FIELD) is not None:
            raise ValueError("Transformer fresh root has unexpected recovery budget or owner")
    elif (not observed.get("anomaly_search_recovery")
          or observed.get("anomaly_search_dispatch", {}).get("state") != "node_started"):
        return None
    authority = reconstruct_anomaly_search_contexts(repo, manager.jobs_dir, identifier, root_execution=root_execution)
    if authority["records"][0]["run"] != observed:
        raise ValueError("Transformer restart Run changed")
    context = authority["contexts"][identifier]
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    evidence = inspect_anomaly_delivery(request)
    authority["recheck"]()
    if not root_execution:
        settle_recovery_exit(repo, manager.jobs_dir, identifier, outcome="succeeded")
        authority = reconstruct_anomaly_search_contexts(repo, manager.jobs_dir, identifier)
    workspace = context.runtime.local_workspace()
    temporary = workspace / (".restart-card-" + uuid.uuid4().hex + ".json")
    destination = workspace / "card.json"
    if destination.resolve() != destination.absolute():
        raise ValueError("Transformer restart card is redirected")
    try:
        with temporary.open("xb") as stream:
            stream.write((workspace / "anomaly/card.json").read_bytes())
        job_context = JobContext(job_id=identifier, device="cpu", job_dir=workspace,
                                 events_path=workspace / "events.jsonl", card_path=temporary)
        summary, acceptance = manager._apply_acceptance(context=job_context,
            production_order=authority["records"][0]["order"], summary=evidence["result"].outputs["summary"])
        current = inspect_anomaly_delivery(request)
        if current["stage_sha256"] != evidence["stage_sha256"] or current["receipt"] != evidence["receipt"]:
            raise ValueError("Transformer restart delivery changed during acceptance")
        authority["recheck"]()
        with repo._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repo._assert_authority(connection, authority["records"])
            final = dict(authority["records"][0]["run"])
            final.update(status="succeeded", finished_at=finished_at, error=None,
                         summary=summary, acceptance=acceptance, acceptance_status=acceptance["status"])
            temporary.replace(destination)
            repo._upsert_run(connection, final)
        return final
    finally:
        temporary.unlink(missing_ok=True)
