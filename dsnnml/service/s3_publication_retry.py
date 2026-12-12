"""New-Run publication-only lineage and exclusive registration.

Reuse original accepted files and fixed versions. Never clone files, run model
code, reset publication budgets or adopt an unrecorded historical publisher.
"""

import hashlib
import re
from contextlib import closing
from copy import deepcopy

from dsnnml.service.order_repository import (
    AuthorityChangedError,
    OrderConflictError,
    _fingerprint,
    _utc_now,
)
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_repository import FIELD as PUBLICATION_FIELD
from dsnnml.service.s3_publication_repository import _json, _state_precedes
from dsnnml.service.s3_publication_settlement import RESULT_FIELDS, _digest, _existing

FIELD = "s3_publication_retry"
CONTRACT = "s3-publication-retry-v1"


def publication_state(repository, record):
    if "s3_publication_preparation_settlement" in record["run"]:
        from dsnnml.service.s3_preparation_settlement import publication_state as prepared_state

        return prepared_state(repository, record)
    return record["run"].get(PUBLICATION_FIELD)


def _failed_source(repository, record):
    if "s3_publication_preparation_settlement" in record["run"]:
        publication_state(repository, record)
    elif not _existing(record["run"], "failed"):
        raise OrderConflictError("publication retry requires an owned failed settlement")


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info or info.get("internal_execution_contract") == CONTRACT:
            raise OrderConflictError("publication retry requires its owning registration")
        return info
    _claim(current)
    if FIELD in info and _json(info[FIELD]) != _json(current[FIELD]):
        old, new = info[FIELD], current[FIELD]
        if (type(old) is not dict or old.get("phase") != "pending" or new["phase"] != "started"
                or _json({**old, "phase": "started"}) != _json(new)):
            raise OrderConflictError("publication retry lineage and dispatch gate are immutable")
    if (current.get("status") == "pending" and info.get("status") == "running"
            or current.get("status") != "pending" and info.get("status") == "pending"):
        raise OrderConflictError("publication retry start/reopening requires its owning transaction")
    return {**info, FIELD: deepcopy(current[FIELD])}


def _claim(run):
    value = run.get(FIELD)
    if (type(value) is not dict or set(value) != {"contract", "origin_run_id", "source_run_id", "ancestors", "phase"}
            or value["contract"] != CONTRACT or run.get("internal_execution_contract") != CONTRACT
            or value["phase"] not in {"pending", "started"}
            or value["source_run_id"] != run.get("source_job_id")
            or type(value["ancestors"]) is not list or not value["ancestors"]):
        raise OrderConflictError("publication retry requires its owning lineage registration")
    seen = {run.get("job_id")}
    for item in value["ancestors"]:
        if (type(item) is not dict or set(item) != {"run_id", "checksum"}
                or type(item["run_id"]) is not str or item["run_id"] in seen
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", item["run_id"]) is None
                or type(item["checksum"]) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", item["checksum"]) is None):
            raise OrderConflictError("publication retry lineage is invalid or cyclic")
        seen.add(item["run_id"])
    if (value["ancestors"][0]["run_id"] != value["source_run_id"]
            or value["ancestors"][-1]["run_id"] != value["origin_run_id"]):
        raise OrderConflictError("publication retry origin differs from its complete lineage")
    return value


def ancestors(repository, record, *, connection=None):
    """Read exact registered ancestor observations; no remote I/O or stop inference."""
    run = record["run"]
    if FIELD not in run:
        if run.get("internal_execution_contract") == CONTRACT:
            raise OrderConflictError("publication retry lacks its owning registration")
        return []
    claim = _claim(run)
    if connection is None:
        with closing(repository._connect()) as local:
            return ancestors(repository, record, connection=local)
    records = []
    child = record
    for index, entry in enumerate(claim["ancestors"]):
        parent = repository._run_with_order(connection, entry["run_id"])
        if parent is None or _digest(parent) != entry["checksum"] or _json(parent["order"]) != _json(record["order"]):
            raise AuthorityChangedError("publication ancestor identity changed or is missing")
        previous = parent["run"]
        _failed_source(repository, parent)
        if (previous.get("status") != "failed"
                or type(previous.get("attempt", 1)) is not int or previous.get("attempt", 1) < 1
                or type(child["run"].get("attempt")) is not int
                or child["run"]["attempt"] != previous.get("attempt", 1) + 1
                or child["run"].get("source_job_id") != previous["job_id"]
                or child["run"].get("root_job_id") != (previous.get("root_job_id") or previous["job_id"])
                or any(_json(child["run"].get(name)) != _json(previous.get(name))
                       for name in ("device", "execution_mode", "delivery_options", *RESULT_FIELDS))
                or not _state_precedes(publication_state(repository, parent), child["run"].get(PUBLICATION_FIELD))):
            raise OrderConflictError("publication retry cannot reset source results, receipts or lineage")
        if index + 1 == len(claim["ancestors"]):
            if FIELD in previous or previous.get("internal_execution_contract") == CONTRACT:
                raise OrderConflictError("publication origin is not the original publishing Run")
        elif _json(_claim(previous)["ancestors"]) != _json(claim["ancestors"][index + 1:]):
            raise OrderConflictError("publication retry omits an ancestor")
        records.append(parent)
        child = parent
    return records


def origin(repository, record):
    records = ancestors(repository, record)
    return records[-1] if records else record


def verify_ancestor_stops(repository, record):
    records = ancestors(repository, record)
    observed = _observe_stopped(repository, records)
    if _json(records) != _json(observed):
        raise AuthorityChangedError("publication registered ancestor stop evidence changed")
    return records


def prepare_dispatch(repository, record, config, store):
    run = record["run"]
    claim = _claim(run)
    if (run.get("status") != "pending" or run.get("cancel_requested") or claim["phase"] != "pending"
            or "s3_publication_execution" in run or "s3_publication_settlement" in run):
        raise OrderConflictError("publication retry dispatch requires its unused pending gate")
    records = ancestors(repository, record)
    if _json(run[PUBLICATION_FIELD]) != _json(publication_state(repository, records[0])):
        raise OrderConflictError("undispatched publication retry receipts differ from their source")
    refreshed = _prepare(repository, records[0], config, store)
    if _json(records) != _json(refreshed):
        raise AuthorityChangedError("publication retry sources changed since registration")
    return records


def _observe_stopped(repository, records):
    observed = []
    for record in records:
        run = record["run"]
        if "s3_publication_preparation_settlement" in run:
            _failed_source(repository, record)
            repository.confirm_publication_preparation_stopped(run["job_id"])
            current = repository.get_run_with_order(run["job_id"])
            left, right = deepcopy(record), deepcopy(current)
            left["run"].pop("s3_publication_preparation", None)
            right["run"].pop("s3_publication_preparation", None)
            if _json(left) != _json(right):
                raise AuthorityChangedError("preparation source changed during stop verification")
            _failed_source(repository, current)
        elif (FIELD in run and _claim(run)["phase"] == "pending" and "s3_publication_execution" not in run
                and run.get("status") == "failed" and "s3_publication_settlement" in run
                and run["s3_publication_settlement"]["execution_checksum"] is None
                and run["s3_publication_settlement"]["stop_confirmed"] is False):
            # Only a new owner-registered dispatch gate can prove no dispatch.
            # This is never inferred for a historical root without a journal.
            current = repository.get_run_with_order(run["job_id"])
            if _json(current) != _json(record):
                raise AuthorityChangedError("undispatched publication retry changed")
        else:
            repository.confirm_publication_stopped(run["job_id"])
            current = repository.get_run_with_order(run["job_id"])
            left, right = deepcopy(record), deepcopy(current)
            left["run"].pop("s3_publication_execution", None)
            right["run"].pop("s3_publication_execution", None)
            if _json(left) != _json(right):
                raise AuthorityChangedError("publication source changed during stop verification")
        observed.append(current)
    return observed


def _prepare(repository, source, config, store):
    if (type(source) is not dict or set(source) != {"run", "order"}
            or type(source["run"]) is not dict or type(source["order"]) is not dict
            or source["run"].get("status") != "failed"):
        raise OrderConflictError("publication retry requires an owned failed settlement")
    if type(store) is not S3RemoteArtifactStore or store.profile != config.profile:
        raise OrderConflictError("publication retry requires the approved output store")
    if _json(repository.get_run_with_order(source["run"]["job_id"])) != _json(source):
        raise AuthorityChangedError("publication retry source observation is stale")
    _failed_source(repository, source)
    observed = _observe_stopped(repository, [source, *ancestors(repository, source)])
    source = observed[0]
    from dsnnml.service.s3_publication_receipts import _verify_readback
    from dsnnml.service.s3_publication_settlement import _check_result, _source

    intent = _source(repository, source, config)
    _check_result(repository, source, intent)
    receipts = publication_state(repository, source)["receipts"]
    for role in config.roles:
        if role in receipts:
            _verify_readback(store, receipts[role], None)
    _source(repository, source, config)
    if _json(_observe_stopped(repository, observed)) != _json(observed):
        raise AuthorityChangedError("publication stop facts changed during admission")
    for record in observed:
        if _json(repository.get_run_with_order(record["run"]["job_id"])) != _json(record):
            raise AuthorityChangedError("publication ancestor changed during admission")
    return observed


def _require_tip(repository, connection, records, *, ignore=()):
    allowed = {record["run"]["job_id"] for record in records} | set(ignore)
    rows = connection.execute("SELECT job_id FROM training_runs WHERE order_id = ?", (records[0]["order"]["order_id"],)).fetchall()
    for row in rows:
        if row["job_id"] in allowed:
            continue
        other = repository._run_with_order(connection, row["job_id"])["run"]
        if PUBLICATION_FIELD in other or other.get("status") in {"pending", "running", "canceling"}:
            raise OrderConflictError("publication retry requires the unbranched exclusive order tip")


def reserve(repository, *, source, job_id, config, store, idempotency_key="", reason="publication"):
    source = deepcopy(source)
    if (not isinstance(job_id, str) or not repository._valid_id(job_id)
            or type(idempotency_key) is not str or type(reason) is not str or not reason):
        raise OrderConflictError("publication retry identity is invalid")
    observed = _prepare(repository, source, config, store)
    source = observed[0]
    parent = source["run"]
    if job_id == parent["job_id"]:
        raise OrderConflictError("publication retry must create a different Run")
    if idempotency_key and job_id != "retry-" + hashlib.sha256((parent["job_id"] + "\0" + idempotency_key).encode()).hexdigest()[:20]:
        raise OrderConflictError("publication retry identity differs from its idempotency key")
    attempt = parent.get("attempt", 1)
    if type(attempt) is not int or attempt < 1:
        raise OrderConflictError("publication retry source attempt is invalid")
    claim = dict(contract=CONTRACT, origin_run_id=observed[-1]["run"]["job_id"], source_run_id=parent["job_id"],
                 ancestors=[dict(run_id=item["run"]["job_id"], checksum=_digest(item)) for item in observed], phase="pending")
    pending = dict(job_id=job_id, order_id=parent["order_id"], status="pending", submitted_at=_utc_now(),
                   source_job_id=parent["job_id"], root_job_id=parent.get("root_job_id") or parent["job_id"],
                   attempt=attempt + 1, retry_reason=reason, retry_idempotency_key=idempotency_key,
                   retry_request_fingerprint=_fingerprint(dict(source_job_id=parent["job_id"], reason=reason)),
                   internal_execution_contract=CONTRACT,
                   **{FIELD: claim, PUBLICATION_FIELD: deepcopy(publication_state(repository, source))})
    for name in ("device", "execution_mode", "delivery_options", *RESULT_FIELDS):
        if name in parent:
            pending[name] = deepcopy(parent[name])
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, observed)
        existing = repository._run_with_order(connection, job_id)
        if existing is not None:
            current = existing["run"]
            if (not idempotency_key or _json(existing["order"]) != _json(source["order"])
                    or any(_json(current.get(key)) != _json(pending.get(key)) for key in
                           ("source_job_id", "root_job_id", "attempt", "retry_idempotency_key", "retry_request_fingerprint"))
                    or _json({**_claim(current), "phase": "pending"}) != _json(claim)):
                raise OrderConflictError("publication retry request identity is already used")
            ancestors(repository, existing, connection=connection)
            return current, True
        _require_tip(repository, connection, observed)
        connection.execute("INSERT INTO training_runs (job_id, order_id, status_json, submitted_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                           (job_id, parent["order_id"], _json(pending), pending["submitted_at"], pending["submitted_at"]))
    return pending, False
