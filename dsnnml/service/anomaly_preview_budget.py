"""Atomic preview budget reservations in existing root Run JSON, no new table."""

import re
import time
import uuid
from copy import deepcopy

from dsnnml.service.anomaly_search_recovery_plan import _number
from dsnnml.service.order_repository import OrderConflictError

FIELD = "transformer_search_preview_budget"
EXECUTION_FIELD = "transformer_search_recovery_reservation"
PREVIEW_GATE_FIELD = "transformer_search_preview_gate"


def _validate(value, total):
    if (not isinstance(value, dict) or set(value) != {"schema_version", "total_seconds", "charged_seconds", "active", "last"}
            or value["schema_version"] != "1.0" or not _number(total) or not 1 <= total <= 3600
            or value["total_seconds"] != total
            or not _number(value["charged_seconds"])):
        raise ValueError("Transformer persistent preview budget is invalid")


def _validate_active(repository, value, gate, expected):
    """Validate persisted ownership before any launch, close, or settlement."""
    if (set(expected) != {"operation_id", "source_run_id", "prior_charged_seconds", "reserved_seconds"}
            or not repository._valid_id(expected["operation_id"])
            or not repository._valid_id(expected["source_run_id"])
            or not _number(expected["prior_charged_seconds"])
            or not _number(expected["reserved_seconds"]) or not 0 < expected["reserved_seconds"] <= 45
            or value["charged_seconds"] != expected["prior_charged_seconds"] + expected["reserved_seconds"]
            or value["charged_seconds"] > value["total_seconds"]):
        raise ValueError("Transformer active preview reservation is invalid")
    if (not isinstance(gate, dict) or set(gate) != {"schema_version", "operation_id", "state"}
            or gate["schema_version"] != "1.0" or gate["operation_id"] != expected["operation_id"]):
        raise OrderConflictError("Transformer preview gate owner changed")


def reserve_preview_budget(repository, observations, source_id, operation_id, *, supervised_charge, seconds):
    """Trusted service evidence only. Unknown active operations are never expired.

    Reserve before work; a crashed owner leaves the allowance charged and the
    root fenced. A future reconciler must prove owner exit before settling it.
    """
    observations = deepcopy(observations)
    if (not isinstance(observations, list) or not 1 <= len(observations) <= 32
            or not repository._valid_id(operation_id) or not _number(supervised_charge)
            or not _number(seconds) or not 0 < seconds <= 45):
        raise ValueError("invalid Transformer preview budget reservation")
    if observations[0]["run"]["job_id"] != source_id:
        raise ValueError("Transformer budget source differs")
    for index, item in enumerate(observations):
        run = item["run"]
        parent = observations[index + 1]["run"] if index + 1 < len(observations) else None
        if (run.get("status") != "failed" or run.get("root_job_id") != observations[-1]["run"]["job_id"]
                or item["order"] != observations[0]["order"]
                or (parent is not None and (run.get("source_job_id") != parent["job_id"] or run["attempt"] != parent["attempt"] + 1))
                or (parent is None and (run.get("source_job_id") or run.get("attempt") != 1))):
            raise ValueError("Transformer budget requires a complete failed source chain")
    nodes = observations[0]["order"].get("recipe_snapshot", {}).get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("component") != "TransformerAnomalyDetector":
        raise ValueError("Transformer budget requires standalone search")
    total = nodes[0]["parameters"]["hpo"]["timeout_seconds"]
    if not _number(total) or not 1 <= total <= 3600:
        raise ValueError("invalid Transformer search time limit")
    root_id = observations[-1]["run"]["job_id"]
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, observations)
        root = repository._run_with_order(connection, root_id)["run"]
        if root.get(EXECUTION_FIELD) is not None:
            raise OrderConflictError("Transformer recovery execution already reserved")
        value = root.get(FIELD, dict(schema_version="1.0", total_seconds=total, charged_seconds=0., active=None, last=None))
        _validate(value, total)
        if value["active"] is not None:
            raise OrderConflictError("Transformer preview budget has an active owner")
        if value["last"] is not None and value["last"].get("operation_id") == operation_id:
            raise OrderConflictError("Transformer preview operation was already settled")
        prior = max(value["charged_seconds"], supervised_charge)
        if prior + seconds > total:
            raise TimeoutError("Transformer preview budget exhausted")
        value["active"] = dict(operation_id=operation_id, source_run_id=source_id,
                               prior_charged_seconds=prior, reserved_seconds=seconds)
        value["charged_seconds"] = prior + seconds
        root[FIELD] = value
        root[PREVIEW_GATE_FIELD] = dict(schema_version="1.0", operation_id=operation_id, state="pending")
        repository._upsert_run(connection, root)
    return {"root_run_id": root_id, **deepcopy(value["active"])}


def transition_preview_start(repository, reservation, *, start, observed=None):
    """Win launch permission or permanently close an unused reservation.

    Closing retains the full reserved allowance: no unknown work is refunded.
    A started operation requires separate stopped-process evidence.
    """
    expected = {key: value for key, value in reservation.items() if key != "root_run_id"}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, reservation["root_run_id"])
        if record is None:
            raise OrderConflictError("Transformer preview root missing")
        root = record["run"]
        if observed is not None and root != observed:
            return False
        value = root.get(FIELD)
        if not isinstance(value, dict):
            raise OrderConflictError("Transformer preview budget missing")
        _validate(value, value.get("total_seconds"))
        gate = root.get(PREVIEW_GATE_FIELD)
        _validate_active(repository, value, gate, expected)
        if (not isinstance(gate, dict) or gate.get("schema_version") != "1.0"
                or gate.get("operation_id") != reservation["operation_id"]
                or value["active"] != expected):
            raise OrderConflictError("Transformer preview gate owner changed")
        if gate.get("state") != "pending":
            return False
        gate["state"] = "started" if start else "closed_without_start"
        if not start:
            value.update(active=None, last={**expected,
                "elapsed_seconds": expected["reserved_seconds"], "outcome": "failed"})
        repository._upsert_run(connection, root)
        return True


def reconcile_pending_preview(repository, observed):
    """Restart scan: close only an unchanged failed root's unused permit."""
    if (observed.get("status") != "failed" or observed.get("source_job_id")
            or observed.get("root_job_id") != observed.get("job_id")
            or observed.get(EXECUTION_FIELD) is not None):
        return False
    gate, ledger = observed.get(PREVIEW_GATE_FIELD), observed.get(FIELD)
    if (not isinstance(gate, dict) or gate.get("state") != "pending"
            or not isinstance(ledger, dict) or not isinstance(ledger.get("active"), dict)):
        return False
    reservation = {**ledger["active"], "root_run_id": observed["job_id"]}
    return transition_preview_start(repository, reservation, start=False, observed=observed)


def settle_preview_budget(repository, reservation, *, elapsed_seconds, outcome):
    """Charge success/failure alike; measured overshoot remains charged."""
    if not _number(elapsed_seconds) or outcome not in {"succeeded", "failed"}:
        raise ValueError("invalid Transformer preview settlement")
    root_id = reservation["root_run_id"]
    expected = {key: value for key, value in reservation.items() if key != "root_run_id"}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, root_id)
        if record is None or not isinstance(record["run"].get(FIELD), dict):
            raise OrderConflictError("Transformer preview budget reservation missing")
        root, value = record["run"], record["run"][FIELD]
        _validate(value, value.get("total_seconds"))
        if value["active"] != expected:
            raise OrderConflictError("Transformer preview budget owner changed")
        gate = root.get(PREVIEW_GATE_FIELD)
        _validate_active(repository, value, gate, expected)
        if (not isinstance(gate, dict) or gate.get("operation_id") != reservation["operation_id"]
                or gate.get("state") not in {"pending", "started"}):
            raise OrderConflictError("Transformer preview settlement gate differs")
        charged = expected["prior_charged_seconds"] + elapsed_seconds
        if not _number(charged):
            raise ValueError("Transformer preview charge overflow")
        value.update(charged_seconds=charged, active=None,
                     last={**expected, "elapsed_seconds": elapsed_seconds, "outcome": outcome})
        gate["state"] = "settled"
        repository._upsert_run(connection, root)
    return deepcopy(value)


def reconcile_stopped_preview(repository, jobs_root, observed):
    """Close an abandoned started preview only against exact stopped evidence.

    Conservatively retain the allowance plus the supervised interval. The
    result is failed settlement, never reuse of an uncommitted preview result.
    """
    from dsnnml.service.anomaly_preview_receipt import inspect_preview_exit
    from dsnnml.service.anomaly_search_authority import inspect_anomaly_stopped_sources
    from dsnnml.service.anomaly_search_isolated_preview import preview_request

    if (observed.get("status") != "failed" or observed.get("source_job_id")
            or observed.get("root_job_id") != observed.get("job_id") or observed.get(EXECUTION_FIELD) is not None):
        return False
    gate, ledger = observed.get(PREVIEW_GATE_FIELD), observed.get(FIELD)
    if (not isinstance(gate, dict) or gate.get("state") != "started"
            or not isinstance(ledger, dict) or not isinstance(ledger.get("active"), dict)):
        return False
    _validate(ledger, ledger.get("total_seconds"))
    _validate_active(repository, ledger, gate, ledger["active"])
    reservation = {**ledger["active"], "root_run_id": observed["job_id"]}
    authority = inspect_anomaly_stopped_sources(repository, jobs_root, reservation["source_run_id"], source_only=True)
    if authority["records"][-1]["run"] != observed:
        return False
    request = preview_request(jobs_root, reservation["source_run_id"], authority)
    receipt = inspect_preview_exit(jobs_root, reservation, request)
    authority["recheck"]()
    elapsed = reservation["reserved_seconds"] + receipt["stopped"]["elapsed_seconds"]
    charged = reservation["prior_charged_seconds"] + elapsed
    if not _number(charged):
        raise ValueError("preview restart charge overflow")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authority["records"])
        if inspect_preview_exit(jobs_root, reservation, request) != receipt:
            raise ValueError("preview exit changed before restart settlement")
        root = repository._run_with_order(connection, observed["job_id"])["run"]
        root[FIELD].update(charged_seconds=charged, active=None,
            last={**ledger["active"], "elapsed_seconds": elapsed, "outcome": "failed",
                  "receipt_sha256": receipt["receipt_sha256"], "settlement_reason": "restart_stopped_preview"})
        root[PREVIEW_GATE_FIELD]["state"] = "settled"
        repository._upsert_run(connection, root)
    return True


def budgeted_anomaly_preview(repository, jobs_root, source_id):
    """Service entry: reserve, run isolated preview, debit even on failure.

    Does not reserve a retry Run or grant execution. A crash during the operation
    leaves its prior reservation fenced; it is never silently treated as free.
    """
    from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
    from dsnnml.service.anomaly_search_authority import inspect_anomaly_stopped_sources
    from dsnnml.service.anomaly_search_isolated_preview import isolated_anomaly_preview

    started = time.monotonic()
    authority = inspect_anomaly_stopped_sources(repository, jobs_root, source_id, source_only=True)
    total = authority["contexts"][source_id].parameters["hpo"]["timeout_seconds"]
    ledger = authority["records"][-1]["run"].get(FIELD)
    if ledger is not None:
        _validate(ledger, total)
    prior = max(authority["sources"][source_id]["charged_elapsed_seconds"], ledger["charged_seconds"] if ledger else 0.)
    baseline = prior + time.monotonic() - started
    seconds = min(45., total - baseline)
    if seconds <= 0:
        raise TimeoutError("Transformer preview budget exhausted")
    work_started = time.monotonic()
    reservation = reserve_preview_budget(repository, authority["records"], source_id, uuid.uuid4().hex,
                                         supervised_charge=baseline, seconds=seconds)
    try:
        result = isolated_anomaly_preview(repository, jobs_root, source_id, _reservation=reservation)
    except PreviewOwnershipUnknown:
        raise  # Unknown spawn/exit/evidence ownership must retain the reservation.
    except Exception:
        settle_preview_budget(repository, reservation,
                              elapsed_seconds=time.monotonic() - work_started, outcome="failed")
        raise
    else:
        settled = settle_preview_budget(repository, reservation,
                                        elapsed_seconds=time.monotonic() - work_started, outcome="succeeded")
    # BaseException interruptions deliberately bypass settlement: host control
    # flow loss is not proof the isolated child exited. Preserve its reservation.
    if settled["charged_seconds"] >= total:
        raise TimeoutError("Transformer preview consumed remaining budget")
    # Settlement intentionally changed the root record. Return a newly observed
    # authority rather than the stale active-lease observation from the child.
    fresh = inspect_anomaly_stopped_sources(repository, jobs_root, source_id, source_only=True)
    def without_budget(records):
        records = deepcopy(records)
        for record in records:
            record["run"].pop(FIELD, None)
            record["run"].pop(PREVIEW_GATE_FIELD, None)
        return records
    if (fresh["sources"] != result["sources"] or without_budget(fresh["records"]) != without_budget(result["records"])
            or fresh["records"][-1]["run"].get(FIELD) != settled):
        raise OrderConflictError("Transformer authority changed during budget settlement")
    preview = {**result["preview"], "charged_elapsed_seconds": settled["charged_seconds"],
               "remaining_seconds": total - settled["charged_seconds"], "budget_persisted": True}
    return {**fresh, "preview": preview, "budget": settled,
            "pending_checks": ["transactional_retry_reservation", "execution_recheck"]}


def recovery_claim(source, initial_run, evidence):
    """Validate internal preview evidence before the repository transaction."""
    if not isinstance(evidence, dict) or set(evidence) != {"budget", "source_progress_sha256", "search_identity_sha256"}:
        raise ValueError("Transformer retry evidence fields differ")
    nodes = source["order"].get("recipe_snapshot", {}).get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("component") != "TransformerAnomalyDetector":
        raise ValueError("Transformer retry requires standalone search")
    total = nodes[0]["parameters"]["hpo"]["timeout_seconds"]
    budget = evidence["budget"]
    _validate(budget, total)
    last = budget["last"]
    if (budget["active"] is not None or not isinstance(last, dict) or last.get("outcome") != "succeeded"
            or last.get("source_run_id") != source["run"]["job_id"] or budget["charged_seconds"] >= total
            or any(not isinstance(evidence[key], str) or re.fullmatch("[0-9a-f]{64}", evidence[key]) is None
                   for key in ("source_progress_sha256", "search_identity_sha256"))):
        raise ValueError("Transformer retry requires settled successful preview with remaining budget")
    return {"run_id": initial_run["job_id"], "root_run_id": source["run"]["root_job_id"],
            "preview_budget": deepcopy(budget),
            "source_run_id": source["run"]["job_id"], "preview_operation_id": last["operation_id"],
            "charged_seconds": budget["charged_seconds"], "source_progress_sha256": evidence["source_progress_sha256"],
            "search_identity_sha256": evidence["search_identity_sha256"]}


def claim_recovery_in_transaction(repository, connection, claim, evidence, observations):
    """Called only inside reserve_retry's transaction, before child insertion."""
    root_id = claim["root_run_id"]
    if not any(record["run"]["job_id"] == root_id for record in observations):
        raise ValueError("Transformer retry requires observed root authority")
    root = repository._run_with_order(connection, root_id)["run"]
    if root.get(FIELD) != evidence["budget"] or root.get(EXECUTION_FIELD) is not None:
        raise OrderConflictError("Transformer recovery budget changed or already reserved")
    root[EXECUTION_FIELD] = deepcopy(claim)
    repository._upsert_run(connection, root)


def settle_recovery_exit(repository, jobs_root, run_id, *, outcome):
    """Settle a reported worker exit before changing the running Run status.

    Requires a supervisor-sealed request/journal and a stopped owned process
    tree. Missing evidence keeps ownership fenced. Not a caller-time API.
    """
    from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
    from dsnnml.service.anomaly_search_supervision import (
        inspect_anomaly_cancellation,
        inspect_anomaly_exit,
        inspect_anomaly_stopped_failure,
    )
    from dsnnml.service.node_runner import NodeExecutionRequest

    if outcome not in {"succeeded", "failed", "canceled"}:
        raise ValueError("unsupported Transformer settlement outcome")
    # A committed settlement is the durable transaction result, not a fresh
    # permission to execute. Replaying it must work after terminal status and
    # after later children have changed the root budget/owner.
    previous = repository.get_run_with_order(run_id)
    if previous is not None and "anomaly_search_recovery_settlement" in previous["run"]:
        value = previous["run"]["anomaly_search_recovery_settlement"]
        claim = previous["run"].get("anomaly_search_recovery")
        if (not isinstance(value, dict) or set(value) != {
                "schema_version", "outcome", "charged_seconds", "receipt_sha256", "claim"}
                or value["schema_version"] != "1.0" or value["outcome"] != outcome
                or not isinstance(claim, dict) or value["claim"] != claim or claim.get("run_id") != run_id
                or not _number(value["charged_seconds"]) or not _number(claim.get("charged_seconds"))
                or value["charged_seconds"] < claim["charged_seconds"]
                or not isinstance(value["receipt_sha256"], str)
                or re.fullmatch("[0-9a-f]{64}", value["receipt_sha256"]) is None):
            raise ValueError("Transformer committed settlement differs from request")
        return deepcopy(value)
    observed = reconstruct_anomaly_search_contexts(repository, jobs_root, run_id, allow_canceling=True)
    context = observed["contexts"][run_id]
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    def inspect_exit():
        if outcome == "failed" and (request.runtime.local_workspace() / "supervised-anomaly-stopped.json").exists():
            return inspect_anomaly_stopped_failure(request)
        return inspect_anomaly_cancellation(request) if outcome == "canceled" else inspect_anomaly_exit(request, outcome=outcome)
    receipt = inspect_exit()
    child, source = observed["records"][:2]
    claim = child["run"].get("anomaly_search_recovery")
    if not isinstance(claim, dict):
        raise ValueError("Transformer recovery settlement requires reserved child")
    proof = dict(budget=claim.get("preview_budget"), source_progress_sha256=claim.get("source_progress_sha256"),
                 search_identity_sha256=claim.get("search_identity_sha256"))
    if recovery_claim(source, child["run"], proof) != claim:
        raise ValueError("Transformer recovery settlement claim differs")
    # Include the full supervised worker interval, including imports and checks.
    # Imported elapsed may already include part of that interval: overcharge is
    # conservative, never reduce the persistent cumulative budget.
    charged = max(claim["charged_seconds"], receipt["inherited_elapsed_seconds"]) + receipt["elapsed_seconds_upper_bound"]
    if not _number(charged):
        raise ValueError("Transformer recovery settlement charge overflow")
    observed["recheck"]()
    if inspect_exit() != receipt:
        raise ValueError("Transformer exit changed during settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, observed["records"])
        root = repository._run_with_order(connection, claim["root_run_id"])["run"]
        if root.get(EXECUTION_FIELD) != claim or root.get(FIELD) != claim["preview_budget"]:
            raise OrderConflictError("Transformer recovery settlement owner changed")
        root[FIELD]["charged_seconds"] = charged
        root[EXECUTION_FIELD] = None
        settled_child = deepcopy(child["run"])
        settled_child["anomaly_search_recovery_settlement"] = dict(
            schema_version="1.0", outcome=outcome, charged_seconds=charged,
            receipt_sha256=receipt["receipt_sha256"], claim=deepcopy(claim))
        repository._upsert_run(connection, root)
        repository._upsert_run(connection, settled_child)
    return deepcopy(settled_child["anomaly_search_recovery_settlement"])
