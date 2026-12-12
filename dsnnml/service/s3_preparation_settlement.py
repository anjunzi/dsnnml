"""Immutable failure closure for a recorded, never-dispatched preparation.

No formal intent fabrication, file re-freeze, upload, or recovery permission.
The separate record cannot masquerade as a publisher execution settlement.
"""

from contextlib import closing
from copy import deepcopy

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now
from dsnnml.service.s3_publication_handoff import validated as validate_handoff
from dsnnml.service.s3_publication_preparation import FIELD as PREPARATION_FIELD
from dsnnml.service.s3_publication_repository import _json
from dsnnml.service.s3_publication_settlement import _digest, result_checksum

FIELD = "s3_publication_preparation_settlement"
CONTRACT = "s3-preparation-settlement-v1"


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("preparation closure requires its owning transaction")
        return info
    if FIELD in info and _json(info[FIELD]) != _json(current[FIELD]):
        raise OrderConflictError("preparation closure cannot be replaced")
    info = {**info, FIELD: deepcopy(current[FIELD])}
    if _json(info) != _json(current):
        raise OrderConflictError("settled preparation Run is immutable")
    return info


def _evidence(run):
    return dict(preparation_checksum=_digest(run[PREPARATION_FIELD]),
                handoff_checksum=_digest(run["s3_publication_handoff"]),
                publication_checksum=_digest(run["s3_publication"]) if "s3_publication" in run else None,
                result_checksum=result_checksum(run))


def _matches_evidence(run, value):
    observed = _evidence(run)
    if value["preparation_checksum"] != observed["preparation_checksum"]:
        journal = run[PREPARATION_FIELD]
        # Read-only comparison with the earlier active observation. The actual
        # owner may subsequently return or be observed stopped; do not rewrite
        # the negative closure or manufacture a historic return/stop journal.
        if value["stop_confirmed"] is not False or journal["state"] not in {"returned", "stopped"}:
            return False
        active = {**journal, "state": "active", "outcome": None, "stop_observation": None}
        if value["preparation_checksum"] != _digest(active):
            return False
        observed["preparation_checksum"] = value["preparation_checksum"]
    return all(value[key] == item for key, item in observed.items())


def existing(repository, record, outcome):
    gate = validate_handoff(repository, record)
    run = record["run"]
    if (gate is None or gate["phase"] not in {"preparing", "ready"}
            or "s3_publication_execution" in run or "s3_publication_settlement" in run):
        raise OrderConflictError("preparation closure requires its original unconsumed handoff")
    if FIELD not in run:
        return False
    value = run[FIELD]
    if (type(value) is not dict or set(value) != {
            "contract", "outcome", "preparation_checksum", "handoff_checksum", "publication_checksum",
            "result_checksum", "stop_confirmed", "source_verified", "recovery_authorized", "finished_at"}
            or value["contract"] != CONTRACT or value["outcome"] != outcome
            or outcome not in {"failed", "canceled"} or run.get("status") != outcome
            or type(value["finished_at"]) is not str or not value["finished_at"]
            or value["finished_at"] != run.get("finished_at")
            or type(value["stop_confirmed"]) is not bool
            or value["source_verified"] is not False or value["recovery_authorized"] is not False
            or not _matches_evidence(run, value)
            or value["stop_confirmed"] and run[PREPARATION_FIELD]["state"] not in {"returned", "stopped"}):
        raise OrderConflictError("preparation closure differs from original evidence")
    return True


def publication_state(repository, record):
    """Read a fixed failed draft for a new Run; never register on the root."""
    if not existing(repository, record, "failed"):
        raise OrderConflictError("preparation recovery requires its original failed closure")
    run = record["run"]
    if "s3_publication_retry" in run or run.get("internal_execution_contract") == "s3-publication-retry-v1":
        raise OrderConflictError("preparation origin cannot be a disguised publication retry")
    if "s3_publication" in run:
        return deepcopy(run["s3_publication"])
    journal = run[PREPARATION_FIELD]
    from dsnnml.service.s3_publication_intent import S3PublicationIntent

    contract = S3PublicationIntent(journal["intent_json"].encode("utf-8")).state_contract
    return dict(contract=contract, intent_json=journal["intent_json"],
                intent_checksum=journal["intent_checksum"], result_checksum=journal["result_checksum"],
                receipts={}, phase="prepared")


def settle(repository, *, expected, outcome):
    if type(outcome) is not str or outcome not in {"failed", "canceled"}:
        raise OrderConflictError("preparation closure cannot report publication success")
    expected = deepcopy(expected)
    run = expected["run"]
    replayed = existing(repository, expected, outcome)
    if (run.get("status") not in {"running", "canceling", outcome}
            or run.get("order_id") != expected["order"].get("order_id")):
        raise OrderConflictError("preparation failure requires its unchanged original Run")
    if _json(repository.get_run_with_order(run["job_id"])) != _json(expected):
        raise AuthorityChangedError("preparation source changed before closure")
    stopped = False
    if not replayed:
        try:
            repository.confirm_publication_preparation_stopped(run["job_id"])
            stopped = True
        except OrderConflictError:
            # Failure is observable; absent/unknown stop is never a retry grant.
            pass
    current = repository.get_run_with_order(run["job_id"])
    left, right = deepcopy(expected), deepcopy(current)
    left["run"].pop(PREPARATION_FIELD, None)
    right["run"].pop(PREPARATION_FIELD, None)
    if _json(left) != _json(right) or not stopped and _json(current) != _json(expected):
        raise AuthorityChangedError("preparation authority changed during closure")
    existing(repository, current, outcome)
    run = current["run"]
    finished = _utc_now()
    value = dict(contract=CONTRACT, outcome=outcome, **_evidence(run), stop_confirmed=stopped,
                 source_verified=False, recovery_authorized=False, finished_at=finished)
    updated = {**run, FIELD: value, "status": outcome, "finished_at": finished,
               "error": "S3_PREPARATION_CANCELED" if outcome == "canceled" else "S3_PREPARATION_FAILED"}
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        if _json(repository._run_with_order(connection, run["job_id"])) != _json(current):
            raise AuthorityChangedError("preparation authority changed at closure commit")
        if replayed:
            return run, True
        connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                           (_json(updated), finished, run["job_id"]))
    return updated, False
