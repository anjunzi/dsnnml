"""Server-owned synchronous publisher invocation, not a recovery permission.

Separate from training-return evidence. Reuse recorded OS process identity and
the original SQLite Run. No child/tree claim, old-Run backfill or client proof.
The upload coordinator must restrict its invocation to synchronous S3 calls;
these primitives alone do not authorize dispatch or prove arbitrary child exit.
"""

import hashlib
import os
import re
import threading
import uuid
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass

from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError, _utc_now
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process
from dsnnml.service.s3_publication_receipts import _checked_intent
from dsnnml.service.s3_publication_repository import FIELD as PUBLICATION_FIELD
from dsnnml.service.s3_publication_repository import _json

FIELD = "s3_publication_execution"
CONTRACT = "s3-publication-execution-v1"
SCOPE = "recorded_publisher_process_only"


@dataclass(frozen=True)
class _Invocation:
    run_id: str
    nonce: str
    binding: str


def _binding(repository, record, journal):
    identity = {name: record["run"].get(name) for name in (
        "job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
        "execution_mode", "delivery_options", "maintainer_launch")}
    value = dict(database=str(repository.db_path.resolve()), order=record["order"], run=identity,
                 intent_checksum=record["run"][PUBLICATION_FIELD]["intent_checksum"],
                 invocation={name: journal[name] for name in ("contract", "scope", "nonce", "owner", "thread_id")})
    if "s3_publication_retry" in record["run"]:
        value["publication_retry"] = record["run"]["s3_publication_retry"]
    if "s3_publication_preparation" in record["run"]:
        value["preparation"] = record["run"]["s3_publication_preparation"]
        gate = record["run"].get("s3_publication_handoff", {})
        value["handoff_identity"] = {name: gate.get(name) for name in
                                    ("contract", "preparation_binding", "intent_checksum")}
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _validated(repository, record):
    if record is not None:
        from dsnnml.service.s3_publication_handoff import validated as validate_handoff

        validate_handoff(repository, record)
    journal = record["run"].get(FIELD) if record else None
    try:
        if (type(journal) is not dict
                or set(journal) != {"contract", "scope", "nonce", "binding", "owner", "thread_id", "state", "outcome", "stop_observation"}
                or journal["contract"] != CONTRACT or journal["scope"] != SCOPE
                or type(journal["nonce"]) is not str or re.fullmatch(r"[0-9a-f]{32}", journal["nonce"]) is None
                or type(journal["thread_id"]) is not int or journal["thread_id"] <= 0
                or type(journal["owner"]) is not dict or set(journal["owner"]) != {"identity", "sha256"}
                or journal["binding"] != _binding(repository, record, journal)):
            raise ValueError
        valid_state = (
            journal["state"] == "active" and journal["outcome"] is None and journal["stop_observation"] is None
            or journal["state"] == "returned" and journal["outcome"] in {"normal", "exception"} and journal["stop_observation"] is None
            or journal["state"] == "stopped" and journal["outcome"] == "process_exit"
            and type(journal["stop_observation"]) is dict
            and set(journal["stop_observation"]) == {"scope", "status", "reason"}
            and journal["stop_observation"]["scope"] == "single_process_only"
            and journal["stop_observation"]["status"] == "stopped"
            and journal["stop_observation"]["reason"] in {"original_pid_absent", "pid_reused", "original_process_terminated"}
        )
        if not valid_state:
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        raise OrderConflictError("publication execution record missing or changed; no historical backfill") from None
    return journal


def _write(repository, connection, record, journal):
    updated = {**record["run"], FIELD: journal}
    connection.execute("UPDATE training_runs SET status_json = ?, updated_at = ? WHERE job_id = ?",
                       (_json(updated), _utc_now(), updated["job_id"]))


def _require_actor(repository, record, token, actor):
    journal = _validated(repository, record)
    if (type(token) is not _Invocation or record["run"]["job_id"] != token.run_id
            or journal["nonce"] != token.nonce or journal["binding"] != token.binding
            or journal["state"] != "active" or journal["owner"] != actor
            or journal["thread_id"] != threading.get_ident()):
        raise OrderConflictError("publication invocation is closed or belongs to another owner")
    return journal


def require_invocation(repository, record, token):
    """Owned runs cannot use unowned receipt writes or a closed/copied token."""
    if record is None or FIELD not in record["run"]:
        if token is not None:
            raise OrderConflictError("publication invocation has no registered owner")
        return
    if type(token) is not _Invocation:
        raise OrderConflictError("publication receipt requires its active invocation")
    _require_actor(repository, record, token, capture_pod_process(os.getpid()))


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("publication execution must be registered by its owner")
        return info
    existing = current[FIELD]
    if FIELD in info and _json(info[FIELD]) != _json(existing):
        old, new = deepcopy(info[FIELD]), deepcopy(existing)
        if type(old) is not dict or type(new) is not dict:
            raise OrderConflictError("publication execution cannot be replaced")
        old_state = tuple(old.pop(key, None) for key in ("state", "outcome", "stop_observation"))
        new_state = tuple(new.pop(key, None) for key in ("state", "outcome", "stop_observation"))
        if (old_state != ("active", None, None) or new_state[0] not in {"returned", "stopped"}
                or _json(old) != _json(new)):
            raise OrderConflictError("publication execution cannot be replaced or closed by a status writer")
    return {**info, FIELD: deepcopy(existing)}


@contextmanager
def execution(repository, *, expected, config, store=None):
    """Register once, run the trusted synchronous body, durably record return.

    A failure to record return is not converted to success or guessed stop.
    No code here uploads, starts children or changes a Run's terminal state.
    """
    expected = deepcopy(expected)
    from dsnnml.service.s3_publication_retry import FIELD as RETRY_FIELD
    from dsnnml.service.s3_publication_retry import _require_tip, prepare_dispatch

    recovered = RETRY_FIELD in expected["run"]
    observations = prepare_dispatch(repository, expected, config, store) if recovered else []
    if not recovered:
        _checked_intent(repository, expected, config)
    if FIELD in expected["run"] or not recovered and expected["run"][PUBLICATION_FIELD]["receipts"]:
        raise OrderConflictError("publication execution requires a fresh registered intent, not historical uploads")
    active = deepcopy(expected)
    if recovered:
        active["run"]["status"] = "running"
        active["run"][RETRY_FIELD]["phase"] = "started"
    actor = capture_pod_process(os.getpid())
    journal = dict(contract=CONTRACT, scope=SCOPE, nonce=uuid.uuid4().hex, owner=actor,
                   thread_id=threading.get_ident(), state="active", outcome=None, stop_observation=None)
    journal["binding"] = _binding(repository, active, journal)
    from dsnnml.service.s3_publication_handoff import consume

    active["run"] = consume(repository, active, journal)
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, expected["run"]["job_id"])
        if _json(current) != _json(expected):
            raise AuthorityChangedError("publication source changed before execution registration")
        if recovered:
            repository._assert_authority(connection, observations)
            _require_tip(repository, connection, observations, ignore=(expected["run"]["job_id"],))
        _write(repository, connection, active, journal)
    token = _Invocation(expected["run"]["job_id"], journal["nonce"], journal["binding"])
    outcome = "exception"
    try:
        yield token
        outcome = "normal"
    finally:
        returned_actor = capture_pod_process(os.getpid())
        with closing(repository._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            current = repository._run_with_order(connection, token.run_id)
            current_journal = _require_actor(repository, current, token, returned_actor)
            _write(repository, connection, current, {**current_journal, "state": "returned", "outcome": outcome})


def confirm_stopped(repository, run_id):
    """Persist observed original-process exit, or read authenticated body return.

    This is a limited stop fact. Recovery must still validate intent, source,
    lineage, exclusive storage and the qualified synchronous publisher scope.
    """
    before = repository.get_run_with_order(run_id)
    journal = _validated(repository, before)
    owner = journal["owner"]
    observed = observe_pod_process(owner["identity"], expected_sha256=owner["sha256"])
    if observed["status"] == "unknown" or journal["state"] != "returned" and observed["status"] != "stopped":
        raise OrderConflictError("publication owner is not stopped or observation is unknown")
    with closing(repository._connect()) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, run_id)
        if _json(current) != _json(before):
            raise AuthorityChangedError("publication source changed before stop confirmation")
        if journal["state"] == "active":
            journal = {**journal, "state": "stopped", "outcome": "process_exit", "stop_observation": observed}
            _write(repository, connection, current, journal)
    return dict(contract="s3-publication-stop-fact-v1", scope=SCOPE, run_id=run_id,
                method="owner_return" if journal["state"] == "returned" else "process_exit",
                binding=journal["binding"], journal_checksum="sha256:" + hashlib.sha256(_json(journal).encode("utf-8")).hexdigest(),
                recovery_authorized=False)
