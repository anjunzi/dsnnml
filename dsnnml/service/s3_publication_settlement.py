"""Owner-only Run terminal publication transactions using original artifacts.

Final source/version reads precede the SQLite compare-and-swap. Execution
success preserves the existing, separately evaluated acceptance decision.
No training, export, model-card rewrite or permission to retry is issued here.
"""

import hashlib
import json
import os
import re
import stat
from contextlib import closing
from copy import deepcopy

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import _plain, load_publication_intent
from dsnnml.service.s3_publication_repository import FIELD as PUBLICATION_FIELD
from dsnnml.service.s3_publication_repository import _json

FIELD = "s3_publication_settlement"
RESULT_FIELDS = ("summary", "acceptance", "acceptance_status")


def _digest(value):
    return "sha256:" + hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def result_checksum(run):
    """Freeze already computed results at intent registration, not after upload."""
    if not any(key in run for key in RESULT_FIELDS):
        return None
    if (not all(key in run for key in RESULT_FIELDS)
            or type(run["summary"]) is not dict or type(run["acceptance"]) is not dict
            or run["acceptance_status"] not in {"passed", "failed", "error", "not_requested"}
            or run["acceptance"].get("status") != run["acceptance_status"]
            or _json(run["summary"].get("acceptance")) != _json(run["acceptance"])
            or run["summary"].get("acceptance_status") != run["acceptance_status"]):
        raise OrderConflictError("publication requires consistent precomputed results")
    return _digest({key: run[key] for key in RESULT_FIELDS})


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("publication settlement requires its owning transaction")
        return info
    if FIELD in info and _json(info[FIELD]) != _json(current[FIELD]):
        raise OrderConflictError("publication settlement is immutable")
    info = {**info, FIELD: deepcopy(current[FIELD])}
    if _json(info) != _json(current):
        raise OrderConflictError("settled publication Run is immutable")
    return info


def _source(repository, record, config):
    from dsnnml.service.s3_publication_retry import origin, publication_state

    run = record["run"]
    source_id = origin(repository, record)["run"]["job_id"]
    state = publication_state(repository, record)
    intent = load_publication_intent(
        state["intent_json"].encode("utf-8"), checksum=state["intent_checksum"], config=config,
        source_root=repository.jobs_dir.absolute() / source_id, source_run_id=source_id,
        order_id=record["order"]["order_id"], order_checksum=_digest(record["order"]),
    )
    from dsnnml.service.s3_publication_receipts import validate_state

    validate_state(state, intent, config)
    if state.get("result_checksum") is None or state["result_checksum"] != result_checksum(run):
        raise OrderConflictError("publication lacks unchanged pre-upload result evidence")
    return intent


def _check_result(repository, record, intent):
    from dsnnml.service.acceptance import evaluate_acceptance, variable_units_from_bindings

    original = json.loads(intent.payload)
    metadata = original["objects"]["model_card"]
    path = repository.jobs_dir.absolute() / original["source_run_id"] / metadata["path"]
    # Bounded by the already pinned card size, including during a replacement.
    before = _plain(path)
    if not stat.S_ISREG(before.st_mode) or before.st_size != metadata["size_bytes"]:
        raise OrderConflictError("publication card is no longer the original regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(str(path), flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino, opened.st_size) != (before.st_dev, before.st_ino, before.st_size):
            raise OrderConflictError("publication card changed before bounded read")
        payload = stream.read(metadata["size_bytes"] + 1)
    if len(payload) != metadata["size_bytes"] or "sha256:" + hashlib.sha256(payload).hexdigest() != metadata["checksum"]:
        raise OrderConflictError("publication card changed during result recheck")
    card = json.loads(payload)
    if type(card) is not dict:
        raise OrderConflictError("publication card must contain original evaluated acceptance")
    run, order = record["run"], record["order"]
    evaluated = evaluate_acceptance(order.get("acceptance_criteria", []), run["summary"], card,
                                    variable_units=variable_units_from_bindings(order.get("data_bindings")))
    if _json(evaluated) != _json(run["acceptance"]) or _json(card.get("acceptance")) != _json(evaluated):
        raise OrderConflictError("publication acceptance differs from the original result")


def _existing(run, outcome):
    if FIELD not in run:
        return False
    value = run[FIELD]
    state = run.get(PUBLICATION_FIELD, {})
    journal = run.get("s3_publication_execution")
    if (type(value) is not dict
            or set(value) != {"contract", "outcome", "intent_checksum", "publication_checksum", "result_checksum",
                              "execution_checksum", "stop_confirmed", "source_verified", "finished_at"}
            or value["contract"] != "s3-publication-settlement-v1" or value["outcome"] != outcome
            or run.get("status") != outcome or value["finished_at"] != run.get("finished_at")
            or type(value["finished_at"]) is not str or not value["finished_at"]
            or value["intent_checksum"] != state.get("intent_checksum")
            or value["publication_checksum"] != _digest(state)
            or value["result_checksum"] != state.get("result_checksum")
            or any(value[name] is not None and (type(value[name]) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", value[name]) is None)
                   for name in ("result_checksum", "execution_checksum"))
            or type(value["stop_confirmed"]) is not bool or type(value["source_verified"]) is not bool
            or value["source_verified"] != (outcome == "succeeded")
            or outcome == "succeeded" and not value["stop_confirmed"]
            or value["stop_confirmed"] and value["execution_checksum"] != _digest(journal)):
        raise OrderConflictError("publication settlement differs from its original evidence")
    if (journal is None) != (value["execution_checksum"] is None):
        raise OrderConflictError("publication execution record was erased or injected after settlement")
    return True


def settle(repository, *, expected, config, outcome, store=None, cancel_check=None):
    expected = deepcopy(expected)
    if outcome not in {"succeeded", "failed", "canceled"}:
        raise OrderConflictError("unsupported publication settlement outcome")
    if (type(expected) is not dict or set(expected) != {"run", "order"}
            or type(expected["run"]) is not dict or type(expected["order"]) is not dict):
        raise OrderConflictError("publication settlement requires an authoritative Run")
    run = expected["run"]
    if "s3_publication_preparation" in run or "s3_publication_preparation_settlement" in run:
        from dsnnml.service.s3_publication_handoff import validated as validate_handoff

        gate = validate_handoff(repository, expected)
        if gate is not None and gate["phase"] != "started":
            from dsnnml.service.s3_preparation_settlement import settle as close_preparation

            return close_preparation(repository, expected=expected, outcome=outcome)
    replayed = _existing(run, outcome)
    if outcome != "succeeded":
        return _failure(repository, expected, outcome, replayed=replayed)
    if (run.get("status") != ("succeeded" if replayed else "running") or run.get("cancel_requested")
            or run.get("order_id") != expected["order"].get("order_id")):
        raise OrderConflictError("publication success requires an uncanceled running source")
    if type(store) is not S3RemoteArtifactStore or store.profile != config.profile:
        raise OrderConflictError("publication settlement requires the approved output store")

    def guard():
        if cancel_check:
            cancel_check()
        if _json(repository.get_run_with_order(run["job_id"])) != _json(expected):
            raise AuthorityChangedError("publication authority changed before settlement")

    guard()
    from dsnnml.service.s3_publication_retry import ancestors, verify_ancestor_stops

    verify_ancestor_stops(repository, expected)
    intent = _source(repository, expected, config)
    _check_result(repository, expected, intent)
    if set(run[PUBLICATION_FIELD]["receipts"]) != set(config.roles):
        raise OrderConflictError("publication success requires all configured fixed receipts")
    stop = repository.confirm_publication_stopped(run["job_id"])
    journal = run.get("s3_publication_execution", {})
    if journal.get("state") != "returned" or journal.get("outcome") != "normal":
        raise OrderConflictError("publication success requires its normal authenticated return")
    from dsnnml.service.s3_publication_receipts import _verify_readback

    for role in config.roles:
        _verify_readback(store, run[PUBLICATION_FIELD]["receipts"][role], guard)
    _source(repository, expected, config)
    verify_ancestor_stops(repository, expected)
    if repository.confirm_publication_stopped(run["job_id"]) != stop:
        raise AuthorityChangedError("publication stop observation changed before settlement")
    guard()
    finished = _utc_now()
    settlement = dict(contract="s3-publication-settlement-v1", outcome=outcome,
                      intent_checksum=run[PUBLICATION_FIELD]["intent_checksum"],
                      publication_checksum=_digest(run[PUBLICATION_FIELD]), result_checksum=result_checksum(run),
                      execution_checksum=_digest(journal), stop_confirmed=True, source_verified=True,
                      finished_at=finished)
    updated = {**run, FIELD: settlement, "status": outcome, "finished_at": finished}
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, run["job_id"])
        if _json(current) != _json(expected):
            raise AuthorityChangedError("publication authority changed at settlement commit")
        ancestors(repository, current, connection=connection)
        if replayed:
            return run, True
        connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                           (_json(updated), finished, run["job_id"]))
    return updated, False


def _failure(repository, expected, outcome, *, replayed=False):
    """Failure is observable even when stop/source cannot be confirmed.

    An unconfirmed closure never grants recovery. Future retry must freshly
    validate source bytes, original ownership and stop facts, not this flag.
    """
    run = expected["run"]
    if (run.get("status") not in {"running", "canceling", outcome}
            or run.get("order_id") != expected["order"].get("order_id")
            or type(run.get(PUBLICATION_FIELD)) is not dict):
        raise OrderConflictError("publication failure requires its unchanged original Run")
    if _json(repository.get_run_with_order(run["job_id"])) != _json(expected):
        raise AuthorityChangedError("publication authority changed before failure closure")
    if replayed:
        # Read-only replay is not fresh stop/source verification or retry admission.
        with closing(repository._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if _json(repository._run_with_order(connection, run["job_id"])) != _json(expected):
                raise AuthorityChangedError("publication authority changed before failure replay")
        return run, True
    stop = None
    try:
        stop = repository.confirm_publication_stopped(run["job_id"])
    except OrderConflictError:
        # Do not backfill absent invocation records or infer exit from a failure.
        pass
    current = repository.get_run_with_order(run["job_id"])
    before_base, after_base = deepcopy(expected), deepcopy(current)
    before_base["run"].pop("s3_publication_execution", None)
    after_base["run"].pop("s3_publication_execution", None)
    if _json(before_base) != _json(after_base):
        raise AuthorityChangedError("publication authority changed during failure closure")
    if stop is None and _json(current) != _json(expected):
        raise AuthorityChangedError("unconfirmed publication invocation changed during failure closure")
    run = current["run"]
    finished = _utc_now()
    journal = run.get("s3_publication_execution")
    settlement = dict(contract="s3-publication-settlement-v1", outcome=outcome,
                      intent_checksum=run[PUBLICATION_FIELD]["intent_checksum"],
                      publication_checksum=_digest(run[PUBLICATION_FIELD]),
                      result_checksum=run[PUBLICATION_FIELD].get("result_checksum"),
                      execution_checksum=_digest(journal) if journal is not None else None,
                      stop_confirmed=stop is not None, source_verified=False, finished_at=finished)
    updated = {**run, FIELD: settlement, "status": outcome, "finished_at": finished,
               "error": "S3_PUBLICATION_CANCELED" if outcome == "canceled" else "S3_PUBLICATION_FAILED"}
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        if _json(repository._run_with_order(connection, run["job_id"])) != _json(current):
            raise AuthorityChangedError("publication authority changed at failure commit")
        connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                           (_json(updated), finished, run["job_id"]))
    return updated, False
