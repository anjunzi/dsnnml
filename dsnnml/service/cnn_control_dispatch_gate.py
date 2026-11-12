"""Durable pre-budget fence: close and reservation compete in one transaction.

Closing proves only that this registered retry cannot acquire its first budget
reservation. Reserved/unknown work is never released by status or elapsed time.
"""

from dsnnml.service.cnn_control_budget import FIELD as BUDGET_FIELD
from dsnnml.service.cnn_control_budget import _digest, _validate
from dsnnml.service.cnn_control_retry_claim import FIELD as CLAIM_FIELD
from dsnnml.service.order_repository import OrderConflictError

FIELD = "cnn_control_dispatch_gate"
_REASONS = {"queue_rejected", "canceled", "prelaunch_failed", "service_restart"}


def pending_gate(claim):
    return {"schema_version": "1.0", "state": "pending", "claim_sha256": _digest(claim)}


def _bound(run, root):
    claim, gate = run.get(CLAIM_FIELD), run.get(FIELD)
    if (not isinstance(claim, dict) or not isinstance(gate, dict)
            or gate.get("schema_version") != "1.0" or gate.get("claim_sha256") != _digest(claim)
            or claim.get("attempt_run_id") != run.get("job_id")
            or claim.get("source_run_id") != run.get("source_job_id")
            or claim.get("root_run_id") != run.get("root_job_id")
            or root is None or root["run"]["job_id"] != claim.get("root_run_id")
            or run.get("order_id") != root["order"].get("order_id")):
        raise OrderConflictError("control dispatch gate identity differs")
    ledger = root["run"].get(BUDGET_FIELD)
    if not isinstance(ledger, dict):
        raise OrderConflictError("control dispatch gate root budget missing")
    _validate(ledger, ledger.get("binding"))
    return gate, ledger


def acquire_in_transaction(repository, connection, run_id, root, operation_id):
    run = repository._run_with_order(connection, run_id)["run"]
    if CLAIM_FIELD not in run:
        return  # Internal primitive tests/root training do not register retries.
    gate, _ = _bound(run, root)
    if run.get("status") != "running" or gate != pending_gate(run[CLAIM_FIELD]):
        raise OrderConflictError("control retry dispatch gate is not pending")
    run[FIELD] = {**gate, "state": "budget_reserved", "operation_id": operation_id}
    repository._upsert_run(connection, run)


def close_unreserved(repository, run_id, *, reason, observed=None):
    if reason not in _REASONS:
        raise ValueError("invalid control dispatch close reason")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if record is None or CLAIM_FIELD not in record["run"]:
            return None
        run = record["run"]
        if observed is not None and run != observed:
            return None
        root = repository._run_with_order(connection, run.get("root_job_id"))
        gate, ledger = _bound(run, root)
        if (gate != pending_gate(run[CLAIM_FIELD])
                or any(op["attempt_run_id"] == run_id for op in ledger["operations"].values())):
            return None
        if run.get("status") not in {"pending", "running", "failed", "canceling", "canceled"}:
            return None
        run[FIELD] = {**gate, "state": "closed_unreserved", "reason": reason}
        repository._upsert_run(connection, run)
        return run


def is_closed_unreserved(run, root):
    """Validate an auditable terminal sibling; never mutate or infer liveness."""
    try:
        gate, ledger = _bound(run, root)
    except (ValueError, KeyError, TypeError):
        return False
    return (run.get("status") in {"failed", "canceled"}
        and gate == {**pending_gate(run[CLAIM_FIELD]), "state": "closed_unreserved", "reason": gate.get("reason")}
        and gate.get("reason") in _REASONS
        and not any(op["attempt_run_id"] == run["job_id"] for op in ledger["operations"].values()))
