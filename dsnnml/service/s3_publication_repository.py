"""Owning S3 publication transactions in the existing control-plane Run record.

No schema migration, remote calls or model execution. File checks happen before
the SQLite write lock; the transaction rechecks authoritative Run/order identity.
This registration is not publisher launch, stop proof or recovery admission.
"""

import hashlib
import json
from contextlib import closing
from copy import deepcopy

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now

FIELD = "s3_publication"
REQUIRED_FIELD = "s3_publication_required"


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _without_publication(observation):
    result = deepcopy(observation)
    result["run"].pop(FIELD, None)
    return result


def _state_precedes(before, after):
    """Only independently committed receipt additions may be absent in a snapshot."""
    if (type(before) is not dict or type(after) is not dict
            or type(before.get("receipts")) is not dict or type(after.get("receipts")) is not dict):
        return False
    left, right = deepcopy(before), deepcopy(after)
    old_receipts, new_receipts = left.pop("receipts"), right.pop("receipts")
    return (_json(left) == _json(right)
            and all(role in new_receipts and _json(value) == _json(new_receipts[role])
                    for role, value in old_receipts.items()))


def register_intent(repository, *, expected, intent, config):
    from dsnnml.service.s3_publication_intent import S3PublicationIntent, load_publication_intent

    expected = deepcopy(expected)
    if (type(expected) is not dict or set(expected) != {"run", "order"}
            or type(expected["run"]) is not dict or type(expected["order"]) is not dict
            or type(intent) is not S3PublicationIntent):
        raise ValueError("publication requires an authoritative Run/order and frozen intent")
    run, order = expected["run"], expected["order"]
    job_id, order_id = run.get("job_id"), order.get("order_id")
    if (not isinstance(job_id, str) or not repository._valid_id(job_id)
            or not isinstance(order_id, str) or not repository._valid_id(order_id)
            or run.get("order_id") != order_id or run.get("status") != "running"
            or run.get("cancel_requested")):
        raise OrderConflictError("publication registration requires the unchanged running source")
    checksum = "sha256:" + hashlib.sha256(_json(order).encode("utf-8")).hexdigest()
    checked = load_publication_intent(
        intent.payload, checksum=intent.checksum, config=config,
        source_root=repository.jobs_dir.absolute() / job_id,
        source_run_id=job_id, order_id=order_id, order_checksum=checksum,
    )
    state = dict(contract=checked.state_contract, intent_json=checked.payload.decode("utf-8"),
                 intent_checksum=checked.checksum, receipts={}, phase="prepared")
    from dsnnml.service.s3_publication_settlement import result_checksum

    result_digest = result_checksum(run)
    if result_digest is not None:
        state["result_checksum"] = result_digest
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, job_id)
        comparison = deepcopy(expected)
        if current is not None and FIELD in current["run"]:
            from dsnnml.service.s3_publication_handoff import FIELD as HANDOFF_FIELD
            from dsnnml.service.s3_publication_handoff import validated as validate_handoff

            current_gate = validate_handoff(repository, current)
            expected_gate = comparison["run"].get(HANDOFF_FIELD)
            # Replay only the exact gate advance owned by this intent commit;
            # no other Run/preparer/dispatch change is ignored by the CAS.
            if (current_gate is not None and type(expected_gate) is dict
                    and expected_gate.get("phase") == "preparing"
                    and _json({**expected_gate, "phase": "ready"}) == _json(current_gate)):
                comparison["run"][HANDOFF_FIELD] = deepcopy(current_gate)
        if current is None or _json(_without_publication(current)) != _json(_without_publication(comparison)):
            raise AuthorityChangedError("source Run/order changed before publication registration")
        if FIELD in current["run"]:
            from dsnnml.service.s3_publication_receipts import validate_state

            if not _state_precedes(state, current["run"][FIELD]):
                raise OrderConflictError("publication intent is immutable; original evidence retained")
            validate_state(current["run"][FIELD], checked, config)
            return current["run"], True
        if FIELD in expected["run"]:
            raise AuthorityChangedError("publication observation no longer exists")
        from dsnnml.service.s3_publication_handoff import register_intent as handoff_register

        updated = {**handoff_register(repository, current, state), FIELD: state}
        connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                           (_json(updated), _utc_now(), job_id))
        return updated, False


def protect_status_write(connection, info):
    """All ordinary Run upserts preserve the separately owned publication state."""
    row = connection.execute("SELECT status_json FROM training_runs WHERE job_id = ?", (info["job_id"],)).fetchone()
    current = json.loads(row["status_json"]) if row is not None else {}
    from dsnnml.service.s3_publication_handoff import protect_status_write as protect_handoff

    info = protect_handoff(current, info)
    from dsnnml.service.s3_publication_preparation import (
        protect_status_write as protect_preparation,
    )

    info = protect_preparation(current, info)
    from dsnnml.service.s3_preparation_settlement import (
        protect_status_write as protect_preparation_settlement,
    )

    info = protect_preparation_settlement(current, info)
    if REQUIRED_FIELD in current:
        immutable = ("job_id", "order_id", "device", "execution_mode", "delivery_options", "source_job_id",
                     "root_job_id", "attempt", "internal_execution_contract", "maintainer_launch")
        if any(_json(info.get(key)) != _json(current.get(key)) for key in immutable):
            raise OrderConflictError("publication preparation identity is immutable")
        if (FIELD not in current
                and (info.get("status") not in {"running", "canceling", "failed", "canceled"}
                     or current.get("status") in {"failed", "canceled"} and info.get("status") != current["status"]
                     or current.get("status") == "canceling" and info.get("status") == "running")):
            raise OrderConflictError("publication preparation cannot report success or reopen execution")
        # A stale training/failure snapshot must not erase the output obligation
        # or already accepted results before the intent transaction is committed.
        info = dict(info)
        for key in (REQUIRED_FIELD, "summary", "acceptance", "acceptance_status"):
            if key not in current:
                continue
            if key in info and _json(info[key]) != _json(current[key]):
                raise OrderConflictError("publication preparation evidence cannot be replaced")
            info[key] = deepcopy(current[key])
    from dsnnml.service.s3_publication_execution import protect_status_write as protect_execution

    info = protect_execution(current, info)
    from dsnnml.service.s3_publication_retry import FIELD as RETRY_FIELD
    from dsnnml.service.s3_publication_retry import protect_status_write as protect_retry

    info = protect_retry(current, info)
    from dsnnml.service.s3_publication_settlement import FIELD as SETTLEMENT_FIELD
    from dsnnml.service.s3_publication_settlement import RESULT_FIELDS
    from dsnnml.service.s3_publication_settlement import protect_status_write as protect_settlement

    info = protect_settlement(current, info)
    if SETTLEMENT_FIELD in current:
        return info
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("publication state must be registered by its owner")
        return info
    if FIELD in info and not _state_precedes(info[FIELD], current[FIELD]):
        raise OrderConflictError("status writer cannot replace owned publication state")
    immutable = ("job_id", "order_id", "device", "execution_mode", "delivery_options", "source_job_id", "root_job_id", "attempt", "internal_execution_contract", "maintainer_launch")
    if any(_json(info.get(key)) != _json(current.get(key)) for key in immutable):
        raise OrderConflictError("publication source identity is immutable")
    if any(_json(info.get(key)) != _json(current.get(key)) for key in RESULT_FIELDS):
        raise OrderConflictError("publication precomputed results are immutable")
    allowed_statuses = {"running", "canceling", "failed", "canceled"}
    if RETRY_FIELD in current and current.get("status") == "pending":
        allowed_statuses.add("pending")
    if (info.get("status") not in allowed_statuses
            or current.get("status") in {"failed", "canceled"} and info.get("status") != current["status"]
            or current.get("status") == "canceling" and info.get("status") == "running"):
        raise OrderConflictError("publication success/reopening requires its owning transaction")
    return {**info, FIELD: deepcopy(current[FIELD])}
