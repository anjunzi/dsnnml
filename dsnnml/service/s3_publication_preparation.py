"""Owner-recorded pre-intent preparation, not upload or recovery permission.

Pin already accepted local bytes before the distinct intent transaction. Only
the recorded synchronous preparation invocation may attest its return. This
cannot authenticate old files retroactively, prove training-tree exit or PUT.
"""

import hashlib
import os
import re
import threading
import uuid
from contextlib import closing, contextmanager
from copy import deepcopy

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process
from dsnnml.service.s3_publication_intent import S3PublicationIntent, load_publication_intent
from dsnnml.service.s3_publication_repository import _json
from dsnnml.service.s3_publication_settlement import result_checksum

FIELD = "s3_publication_preparation"
CONTRACT = "s3-publication-preparation-v1"
SCOPE = "recorded_preparer_process_only"


def _binding(repository, record, journal):
    identity = {name: record["run"].get(name) for name in (
        "job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
        "execution_mode", "delivery_options", "internal_execution_contract", "maintainer_launch",
        "s3_publication_required")}
    value = dict(database=str(repository.db_path.resolve()), order=record["order"], run=identity,
        preparation={name: journal[name] for name in ("contract", "scope", "nonce", "owner", "thread_id",
                                                     "intent_checksum", "result_checksum")})
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _validated(repository, record):
    journal = record["run"].get(FIELD) if record else None
    try:
        if (type(journal) is not dict or set(journal) != {
                "contract", "scope", "nonce", "owner", "thread_id", "binding", "intent_json", "intent_checksum",
                "result_checksum", "state", "outcome", "stop_observation"}
                or journal["contract"] != CONTRACT or journal["scope"] != SCOPE
                or type(journal["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{32}", journal["nonce"]) is None
                or type(journal["thread_id"]) is not int or journal["thread_id"] <= 0
                or type(journal["owner"]) is not dict or set(journal["owner"]) != {"identity", "sha256"}
                or type(journal["intent_json"]) is not str
                or not 0 < len(journal["intent_json"].encode("utf-8")) <= 65536
                or journal["intent_checksum"] != S3PublicationIntent(journal["intent_json"].encode("utf-8")).checksum
                or journal["result_checksum"] is None or journal["result_checksum"] != result_checksum(record["run"])
                or journal["binding"] != _binding(repository, record, journal)):
            raise ValueError
        valid = (
            journal["state"] == "active" and journal["outcome"] is None and journal["stop_observation"] is None
            or journal["state"] == "returned" and journal["outcome"] in {"normal", "exception"} and journal["stop_observation"] is None
            or journal["state"] == "stopped" and journal["outcome"] == "process_exit"
            and type(journal["stop_observation"]) is dict
            and set(journal["stop_observation"]) == {"scope", "status", "reason"}
            and journal["stop_observation"]["scope"] == "single_process_only"
            and journal["stop_observation"]["status"] == "stopped"
            and journal["stop_observation"]["reason"] in {"original_pid_absent", "pid_reused", "original_process_terminated"}
        )
        if not valid:
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        raise OrderConflictError("publication preparation evidence missing or changed; no historical backfill") from None
    return journal


def _write(connection, record, journal):
    updated = {**record["run"], FIELD: journal}
    connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                       (_json(updated), _utc_now(), updated["job_id"]))


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("publication preparation must be registered by its owner")
        return info
    if FIELD in info and _json(info[FIELD]) != _json(current[FIELD]):
        old, new = deepcopy(info[FIELD]), deepcopy(current[FIELD])
        if type(old) is not dict or type(new) is not dict:
            raise OrderConflictError("publication preparation cannot be replaced")
        prior_state = tuple(old.pop(key, None) for key in ("state", "outcome", "stop_observation"))
        new_state = tuple(new.pop(key, None) for key in ("state", "outcome", "stop_observation"))
        if (prior_state != ("active", None, None) or new_state[0] not in {"returned", "stopped"}
                or _json(old) != _json(new)):
            raise OrderConflictError("publication preparation cannot be closed or rebound by status writer")
    return {**info, FIELD: deepcopy(current[FIELD])}


@contextmanager
def preparation(repository, *, expected, intent, config):
    """Persist one real preparer's fixed draft before the intent registration.

    No S3 access, child process, model execution, terminal settlement or retry.
    If this evidence cannot commit, later recovery must not manufacture it.
    """
    expected = deepcopy(expected)
    if (type(expected) is not dict or set(expected) != {"run", "order"}
            or type(expected["run"]) is not dict or type(expected["order"]) is not dict
            or type(intent) is not S3PublicationIntent):
        raise OrderConflictError("publication preparation requires authoritative source and fixed draft")
    run, order = expected["run"], expected["order"]
    from dsnnml.service.s3_publication_handoff import REQUIRED_CONTRACT

    required = run.get("s3_publication_required")
    if (run.get("status") != "running" or run.get("cancel_requested")
            or run.get("order_id") != order.get("order_id")
            or not repository._valid_id(run.get("job_id", ""))
            or any(key in run for key in (FIELD, "s3_publication", "s3_publication_execution", "s3_publication_retry", "s3_publication_settlement"))
            or required != {"contract": REQUIRED_CONTRACT, "config_sha256": config.sha256}
            or result_checksum(run) is None):
        raise OrderConflictError("publication preparation requires an unused running source with accepted results")
    checked = load_publication_intent(intent.payload, checksum=intent.checksum, config=config,
        source_root=repository.jobs_dir.absolute() / run["job_id"], source_run_id=run["job_id"],
        order_id=order["order_id"], order_checksum="sha256:" + hashlib.sha256(_json(order).encode()).hexdigest())
    actor = capture_pod_process(os.getpid())
    journal = dict(contract=CONTRACT, scope=SCOPE, nonce=uuid.uuid4().hex, owner=actor,
        thread_id=threading.get_ident(), intent_json=checked.payload.decode("utf-8"), intent_checksum=checked.checksum,
        result_checksum=result_checksum(run), state="active", outcome=None, stop_observation=None)
    journal["binding"] = _binding(repository, expected, journal)
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        if _json(repository._run_with_order(connection, run["job_id"])) != _json(expected):
            raise AuthorityChangedError("publication source changed before preparation registration")
        from dsnnml.service.s3_publication_handoff import FIELD as HANDOFF_FIELD
        from dsnnml.service.s3_publication_handoff import initial

        _write(connection, {**expected, "run": {**run, HANDOFF_FIELD: initial(journal)}}, journal)
    outcome = "exception"
    try:
        yield checked
        outcome = "normal"
    finally:
        returned_actor = capture_pod_process(os.getpid())
        with closing(repository._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            current = repository._run_with_order(connection, run["job_id"])
            observed = _validated(repository, current)
            if (observed != journal or observed["owner"] != returned_actor
                    or observed["thread_id"] != threading.get_ident()):
                raise OrderConflictError("publication preparation return belongs to another invocation")
            _write(connection, current, {**observed, "state": "returned", "outcome": outcome})


def confirm_stopped(repository, run_id):
    before = repository.get_run_with_order(run_id)
    journal = _validated(repository, before)
    owner = journal["owner"]
    observed = observe_pod_process(owner["identity"], expected_sha256=owner["sha256"])
    if observed["status"] == "unknown" or journal["state"] != "returned" and observed["status"] != "stopped":
        raise OrderConflictError("publication preparation owner is not stopped or observation is unknown")
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, run_id)
        if _json(current) != _json(before):
            raise AuthorityChangedError("publication preparation changed during stop observation")
        if journal["state"] == "active":
            journal = {**journal, "state": "stopped", "outcome": "process_exit", "stop_observation": observed}
            _write(connection, current, journal)
    return dict(contract="s3-preparation-stop-fact-v1", scope=SCOPE, run_id=run_id,
        method="owner_return" if journal["state"] == "returned" else "process_exit", binding=journal["binding"],
        journal_checksum="sha256:" + hashlib.sha256(_json(journal).encode()).hexdigest(), recovery_authorized=False)
