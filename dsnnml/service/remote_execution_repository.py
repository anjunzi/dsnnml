"""Durable single-dispatcher ledger for remote node execution.

This module implements the R4.1 persistence boundary only.  It does not
provide HTTP routes, credentials, a Worker daemon, or a registered ``remote``
execution backend.  The SQLite database is deliberately separate from the
production-order control plane so the remote schema can evolve independently.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import typing as _typing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from dsnnml.service.remote_execution_protocol import (
    REMOTE_TERMINAL_STATES,
    RemoteNodeCancelRequest,
    RemoteNodeError,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    validate_remote_cancel_for_task,
    validate_remote_status_for_task,
    validate_remote_status_progression,
)

_SCHEMA_VERSION = 1
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")


def _json_dump(payload: _typing.Dict[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _sha256(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _utc_datetime(value: _typing.Union[datetime, None] = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    if not isinstance(current, datetime) or current.tzinfo is None:
        raise ValueError("remote repository time must be timezone-aware")
    return current.astimezone(timezone.utc)


def _timestamp(value: _typing.Union[datetime, None] = None) -> str:
    return _utc_datetime(value).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: str, *, name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"remote repository {name} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"remote repository {name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"remote repository {name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _require_identifier(name: str, value: str) -> None:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"remote repository {name} is invalid")


class RemoteRepositoryConflictError(ValueError):
    """A durable identity, sequence, or state was reused inconsistently."""


class RemoteRepositoryNotFoundError(LookupError):
    """A referenced attempt, Worker, cancellation, or outbox event is absent."""


class RemoteWorkerAuthorizationError(PermissionError):
    """A Worker instance was presented under a different service identity."""


@dataclass(frozen=True)
class RemoteWorkerRecord:
    """Persisted capacity and capability declaration for one Worker instance."""

    worker_id: str
    service_identity: str
    capabilities: _typing.Tuple[str, ...]
    cpu_cores: int
    memory_mb: int
    accelerator_kind: str
    accelerator_count: int
    max_slots: int
    available_slots: int
    last_seen_at: str


@dataclass(frozen=True)
class RemoteAttemptRecord:
    """Authoritative task and latest accepted status for one attempt."""

    task: RemoteNodeTask
    task_fingerprint: str
    latest_status: RemoteNodeStatus
    assigned_worker_id: str
    claim_expires_at: str
    lease_expires_at: str
    pending_cancel: _typing.Union[RemoteNodeCancelRequest, None]
    terminal: bool


@dataclass(frozen=True)
class RemoteOutboxEvent:
    """One transactionally stored event awaiting DAG/Job aggregation."""

    event_id: int
    event_kind: str
    execution_id: str
    attempt: int
    payload: _typing.Dict[str, Any]
    created_at: str
    acknowledged_at: str


@dataclass(frozen=True)
class RemoteLedgerMetricsSnapshot:
    """Consistent operational gauges derived from the durable ledger."""

    observed_at: str
    workers_registered: int
    workers_online: int
    worker_slots_capacity: int
    worker_slots_available: int
    attempts_by_state: _typing.Dict[str, int]
    queued_claimed: int
    active_leases: int
    expired_leases: int
    pending_cancellations: int
    pending_outbox: int
    oldest_queued_age_seconds: float


class RemoteExecutionRepository:
    """SQLite ledger for a single remote-execution dispatcher instance.

    Multiple Worker processes may call this repository through a future HTTP
    adapter, but only one DSNNML dispatcher instance may own the database.
    Sharing this SQLite file between control-plane hosts is unsupported.
    """

    def __init__(
        self,
        jobs_dir: _typing.Union[str, Path],
        *,
        replay_observer: _typing.Union[Callable[[str], None], None] = None,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_dir / "remote_control_plane.sqlite3"
        self._replay_observer = replay_observer
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            current_version = int(
                connection.execute("PRAGMA user_version").fetchone()[0]
            )
            if current_version > _SCHEMA_VERSION:
                raise RuntimeError(
                    "remote repository schema is newer than this runtime supports"
                )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS remote_attempts (
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    task_json TEXT NOT NULL,
                    task_sha256 TEXT NOT NULL,
                    state TEXT NOT NULL,
                    max_sequence INTEGER NOT NULL,
                    latest_status_json TEXT NOT NULL,
                    assigned_worker_id TEXT NOT NULL DEFAULT '',
                    claim_expires_at TEXT NOT NULL DEFAULT '',
                    lease_expires_at TEXT NOT NULL DEFAULT '',
                    terminal INTEGER NOT NULL DEFAULT 0 CHECK (terminal IN (0, 1)),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (execution_id, attempt)
                );
                CREATE INDEX IF NOT EXISTS ix_remote_attempts_claim
                    ON remote_attempts(state, terminal, claim_expires_at, created_at);
                CREATE INDEX IF NOT EXISTS ix_remote_attempts_lease
                    ON remote_attempts(state, terminal, lease_expires_at);

                CREATE TABLE IF NOT EXISTS remote_status_events (
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    status_sequence INTEGER NOT NULL,
                    status_json TEXT NOT NULL,
                    status_sha256 TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    PRIMARY KEY (execution_id, attempt, status_sequence),
                    FOREIGN KEY (execution_id, attempt)
                        REFERENCES remote_attempts(execution_id, attempt)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS remote_cancellations (
                    cancel_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    cancel_json TEXT NOT NULL,
                    cancel_sha256 TEXT NOT NULL,
                    requested_at TEXT NOT NULL,
                    acknowledged_at TEXT NOT NULL DEFAULT '',
                    acknowledged_worker_id TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (execution_id, attempt)
                        REFERENCES remote_attempts(execution_id, attempt)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS ix_remote_cancellations_pending
                    ON remote_cancellations(execution_id, attempt, acknowledged_at, requested_at);

                CREATE TABLE IF NOT EXISTS remote_workers (
                    worker_id TEXT PRIMARY KEY,
                    service_identity TEXT NOT NULL,
                    capabilities_json TEXT NOT NULL,
                    cpu_cores INTEGER NOT NULL,
                    memory_mb INTEGER NOT NULL,
                    accelerator_kind TEXT NOT NULL,
                    accelerator_count INTEGER NOT NULL,
                    max_slots INTEGER NOT NULL,
                    available_slots INTEGER NOT NULL,
                    last_seen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS remote_outbox (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dedupe_key TEXT NOT NULL UNIQUE,
                    event_kind TEXT NOT NULL,
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    acknowledged_at TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS ix_remote_outbox_pending
                    ON remote_outbox(acknowledged_at, event_id);
                """
            )
            connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    def enqueue_task(
        self,
        task: RemoteNodeTask,
        *,
        enqueued_at: _typing.Union[datetime, None] = None,
    ) -> RemoteAttemptRecord:
        """Persist a task and its initial queued status atomically."""
        task.validate()
        now = _utc_datetime(enqueued_at)
        now_text = _timestamp(now)
        task_json = task.to_json()
        task_fingerprint = _sha256(task_json)
        queued = RemoteNodeStatus(
            execution_id=task.execution_id,
            idempotency_key=task.idempotency_key,
            attempt=task.attempt,
            sequence=1,
            state=RemoteNodeState.QUEUED,
            occurred_at=now_text,
            progress=0.0,
        )
        validate_remote_status_for_task(task, queued)
        queued_json = queued.to_json()

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT * FROM remote_attempts
                WHERE (execution_id = ? AND attempt = ?) OR idempotency_key = ?
                """,
                (task.execution_id, task.attempt, task.idempotency_key),
            ).fetchone()
            if existing is not None:
                same_identity = (
                    existing["execution_id"] == task.execution_id
                    and existing["attempt"] == task.attempt
                    and existing["idempotency_key"] == task.idempotency_key
                )
                if not same_identity or existing["task_json"] != task_json:
                    raise RemoteRepositoryConflictError(
                        "remote attempt identity was reused with a different task"
                    )
                self._observe_replay("enqueue")
                return self._attempt_record(connection, existing)

            connection.execute(
                """
                INSERT INTO remote_attempts (
                    execution_id, attempt, idempotency_key, task_json,
                    task_sha256, state, max_sequence, latest_status_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.execution_id,
                    task.attempt,
                    task.idempotency_key,
                    task_json,
                    task_fingerprint,
                    queued.state.value,
                    queued.sequence,
                    queued_json,
                    now_text,
                    now_text,
                ),
            )
            self._insert_status_event(connection, queued, queued_json, now_text)
            self._insert_outbox(
                connection,
                dedupe_key=self._status_dedupe_key(queued),
                event_kind="status",
                execution_id=task.execution_id,
                attempt=task.attempt,
                payload={"status": queued.to_dict()},
                created_at=now_text,
            )
            row = self._get_attempt_row(connection, task.execution_id, task.attempt)
            return self._attempt_record(connection, row)

    def register_worker(
        self,
        *,
        worker_id: str,
        service_identity: str,
        capabilities: Iterable[str] = (),
        cpu_cores: int = 1,
        memory_mb: int = 1024,
        accelerator_kind: str = "",
        accelerator_count: int = 0,
        max_slots: int = 1,
        available_slots: _typing.Union[int, None] = None,
        observed_at: _typing.Union[datetime, None] = None,
    ) -> RemoteWorkerRecord:
        """Create or refresh one authenticated Worker capacity record."""
        _require_identifier("worker_id", worker_id)
        if not isinstance(service_identity, str) or not service_identity.strip():
            raise ValueError("remote repository service_identity is required")
        if isinstance(capabilities, (str, bytes)):
            raise TypeError("remote repository Worker capabilities must be an iterable of names")
        raw_capabilities = tuple(capabilities)
        if any(
            not isinstance(item, str) or _IDENTIFIER.fullmatch(item) is None
            for item in raw_capabilities
        ):
            raise ValueError("remote repository Worker capabilities are invalid")
        if len(set(raw_capabilities)) != len(raw_capabilities):
            raise ValueError("remote repository Worker capabilities contain duplicates")
        normalized_capabilities = tuple(sorted(raw_capabilities))
        self._require_positive_integer("cpu_cores", cpu_cores)
        self._require_positive_integer("memory_mb", memory_mb)
        self._require_nonnegative_integer("accelerator_count", accelerator_count)
        if bool(accelerator_kind.strip()) != (accelerator_count > 0):
            raise ValueError(
                "remote repository accelerator_kind and accelerator_count must be configured together"
            )
        self._require_positive_integer("max_slots", max_slots)
        selected_available = max_slots if available_slots is None else available_slots
        self._require_nonnegative_integer("available_slots", selected_available)
        if selected_available > max_slots:
            raise ValueError("remote repository available_slots cannot exceed max_slots")
        observed = _timestamp(observed_at)
        capabilities_json = _json_dump({"capabilities": list(normalized_capabilities)})

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM remote_workers WHERE worker_id = ?",
                (worker_id,),
            ).fetchone()
            if existing is not None and existing["service_identity"] != service_identity:
                raise RemoteWorkerAuthorizationError(
                    "remote Worker id belongs to a different service identity"
                )
            active_assignments = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM remote_attempts
                    WHERE assigned_worker_id = ? AND terminal = 0
                    """,
                    (worker_id,),
                ).fetchone()[0]
            )
            if active_assignments > max_slots:
                raise RemoteRepositoryConflictError(
                    "remote Worker max_slots is below its active assignments"
                )
            selected_available = min(
                selected_available,
                max_slots - active_assignments,
            )
            connection.execute(
                """
                INSERT INTO remote_workers (
                    worker_id, service_identity, capabilities_json,
                    cpu_cores, memory_mb, accelerator_kind, accelerator_count,
                    max_slots, available_slots, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(worker_id) DO UPDATE SET
                    capabilities_json = excluded.capabilities_json,
                    cpu_cores = excluded.cpu_cores,
                    memory_mb = excluded.memory_mb,
                    accelerator_kind = excluded.accelerator_kind,
                    accelerator_count = excluded.accelerator_count,
                    max_slots = excluded.max_slots,
                    available_slots = excluded.available_slots,
                    last_seen_at = excluded.last_seen_at
                """,
                (
                    worker_id,
                    service_identity,
                    capabilities_json,
                    cpu_cores,
                    memory_mb,
                    accelerator_kind,
                    accelerator_count,
                    max_slots,
                    selected_available,
                    observed,
                ),
            )
            row = connection.execute(
                "SELECT * FROM remote_workers WHERE worker_id = ?",
                (worker_id,),
            ).fetchone()
            assert row is not None
            return self._worker_record(row)

    def claim_next(
        self,
        *,
        worker_id: str,
        service_identity: str,
        claimed_at: _typing.Union[datetime, None] = None,
        claim_seconds: int = 10,
    ) -> _typing.Union[RemoteAttemptRecord, None]:
        """Atomically claim the oldest compatible queued attempt."""
        self._require_positive_integer("claim_seconds", claim_seconds)
        now = _utc_datetime(claimed_at)
        now_text = _timestamp(now)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            worker_row = self._authorized_worker_row(
                connection,
                worker_id=worker_id,
                service_identity=service_identity,
            )
            replay = connection.execute(
                """
                SELECT * FROM remote_attempts
                WHERE state = ? AND terminal = 0
                  AND assigned_worker_id = ?
                  AND claim_expires_at <> '' AND claim_expires_at > ?
                ORDER BY created_at, execution_id, attempt
                LIMIT 1
                """,
                (RemoteNodeState.QUEUED.value, worker_id, now_text),
            ).fetchone()
            if replay is not None:
                self._observe_replay("claim")
                return self._attempt_record(connection, replay)
            if worker_row["available_slots"] < 1:
                return None
            worker = self._worker_record(worker_row)
            candidates = connection.execute(
                """
                SELECT * FROM remote_attempts
                WHERE state = ? AND terminal = 0
                  AND (assigned_worker_id = '' OR claim_expires_at <= ?)
                ORDER BY created_at, execution_id, attempt
                """,
                (RemoteNodeState.QUEUED.value, now_text),
            ).fetchall()
            for candidate in candidates:
                task = RemoteNodeTask.from_json(candidate["task_json"])
                if not self._worker_matches(worker, task):
                    continue
                old_worker_id = str(candidate["assigned_worker_id"])
                if old_worker_id:
                    self._release_worker_slot(connection, old_worker_id)
                expires = _timestamp(
                    now + timedelta(seconds=min(claim_seconds, task.lease_seconds))
                )
                connection.execute(
                    """
                    UPDATE remote_attempts
                    SET assigned_worker_id = ?, claim_expires_at = ?, updated_at = ?
                    WHERE execution_id = ? AND attempt = ?
                    """,
                    (
                        worker_id,
                        expires,
                        now_text,
                        task.execution_id,
                        task.attempt,
                    ),
                )
                connection.execute(
                    """
                    UPDATE remote_workers
                    SET available_slots = available_slots - 1, last_seen_at = ?
                    WHERE worker_id = ? AND available_slots > 0
                    """,
                    (now_text, worker_id),
                )
                row = self._get_attempt_row(
                    connection,
                    task.execution_id,
                    task.attempt,
                )
                return self._attempt_record(connection, row)
            return None

    def record_worker_status(
        self,
        status: RemoteNodeStatus,
        *,
        reporting_worker_id: str,
        service_identity: str,
        received_at: _typing.Union[datetime, None] = None,
    ) -> RemoteAttemptRecord:
        """Accept one authenticated, sequenced Worker status transactionally."""
        status.validate()
        received = _utc_datetime(received_at)
        received_text = _timestamp(received)
        status_json = status.to_json()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._authorized_worker_row(
                connection,
                worker_id=reporting_worker_id,
                service_identity=service_identity,
            )
            row = self._get_attempt_row(connection, status.execution_id, status.attempt)
            # Replays may disclose the current status and cancellation; authorize
            # the attempt owner before considering any previously accepted body.
            if str(row["assigned_worker_id"]) != reporting_worker_id:
                raise RemoteWorkerAuthorizationError(
                    "remote attempt is not assigned to the reporting Worker"
                )
            if status.worker_id and status.worker_id != reporting_worker_id:
                raise RemoteWorkerAuthorizationError(
                    "remote status worker_id does not match the authenticated Worker"
                )
            task = RemoteNodeTask.from_json(row["task_json"])
            validate_remote_status_for_task(task, status)

            duplicate = connection.execute(
                """
                SELECT status_json FROM remote_status_events
                WHERE execution_id = ? AND attempt = ? AND status_sequence = ?
                """,
                (status.execution_id, status.attempt, status.sequence),
            ).fetchone()
            if duplicate is not None:
                if duplicate["status_json"] != status_json:
                    raise RemoteRepositoryConflictError(
                        "remote status sequence was reused with a different body"
                    )
                self._observe_replay("status")
                return self._attempt_record(connection, row)

            previous = RemoteNodeStatus.from_json(row["latest_status_json"])
            validate_remote_status_progression(previous, status)
            if previous.state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}:
                authoritative_expiry = str(row["lease_expires_at"])
                if not authoritative_expiry or _parse_timestamp(
                    authoritative_expiry,
                    name="lease_expires_at",
                ) <= received:
                    raise RemoteRepositoryConflictError(
                        "remote attempt lease expired before Worker status was accepted"
                    )
            if status.state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}:
                self._validate_authoritative_lease(task, status, received)
            if previous.state is RemoteNodeState.QUEUED:
                claim_expires_at = str(row["claim_expires_at"])
                if not claim_expires_at or _parse_timestamp(
                    claim_expires_at,
                    name="claim_expires_at",
                ) <= received:
                    raise RemoteRepositoryConflictError(
                        "remote attempt claim expired before Worker status was accepted"
                    )

            self._insert_status_event(connection, status, status_json, received_text)
            terminal = status.state in REMOTE_TERMINAL_STATES
            lease_expires_at = (
                _timestamp(
                    _parse_timestamp(
                        status.lease_expires_at,
                        name="lease_expires_at",
                    )
                )
                if status.state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}
                else ""
            )
            connection.execute(
                """
                UPDATE remote_attempts
                SET state = ?, max_sequence = ?, latest_status_json = ?,
                    claim_expires_at = '', lease_expires_at = ?, terminal = ?,
                    updated_at = ?
                WHERE execution_id = ? AND attempt = ?
                """,
                (
                    status.state.value,
                    status.sequence,
                    status_json,
                    lease_expires_at,
                    int(terminal),
                    received_text,
                    status.execution_id,
                    status.attempt,
                ),
            )
            self._insert_outbox(
                connection,
                dedupe_key=self._status_dedupe_key(status),
                event_kind="status",
                execution_id=status.execution_id,
                attempt=status.attempt,
                payload={"status": status.to_dict()},
                created_at=received_text,
            )
            if terminal:
                self._release_worker_slot(connection, reporting_worker_id)
                connection.execute(
                    """
                    UPDATE remote_cancellations
                    SET acknowledged_at = ?, acknowledged_worker_id = ?
                    WHERE execution_id = ? AND attempt = ?
                      AND acknowledged_at = ''
                    """,
                    (
                        received_text,
                        reporting_worker_id,
                        status.execution_id,
                        status.attempt,
                    ),
                )
            updated = self._get_attempt_row(
                connection,
                status.execution_id,
                status.attempt,
            )
            return self._attempt_record(connection, updated)

    def request_cancel(
        self,
        cancel: RemoteNodeCancelRequest,
        *,
        received_at: _typing.Union[datetime, None] = None,
    ) -> RemoteNodeCancelRequest:
        """Persist an idempotent attempt-bound cancellation command."""
        cancel.validate()
        cancel_json = _json_dump(cancel.to_dict())
        received_text = _timestamp(received_at)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            duplicate = connection.execute(
                "SELECT * FROM remote_cancellations WHERE cancel_id = ?",
                (cancel.cancel_id,),
            ).fetchone()
            if duplicate is not None:
                if duplicate["cancel_json"] != cancel_json:
                    raise RemoteRepositoryConflictError(
                        "remote cancel_id was reused with a different body"
                    )
                self._observe_replay("cancel")
                return RemoteNodeCancelRequest.from_dict(
                    json.loads(duplicate["cancel_json"])
                )
            row = self._get_attempt_row(
                connection,
                cancel.execution_id,
                cancel.attempt,
            )
            task = RemoteNodeTask.from_json(row["task_json"])
            validate_remote_cancel_for_task(task, cancel)
            if bool(row["terminal"]):
                raise RemoteRepositoryConflictError(
                    "terminal remote attempt cannot enter cancellation"
                )
            connection.execute(
                """
                INSERT INTO remote_cancellations (
                    cancel_id, execution_id, attempt, cancel_json,
                    cancel_sha256, requested_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    cancel.cancel_id,
                    cancel.execution_id,
                    cancel.attempt,
                    cancel_json,
                    _sha256(cancel_json),
                    received_text,
                ),
            )
            self._insert_outbox(
                connection,
                dedupe_key=f"cancel:{cancel.cancel_id}",
                event_kind="cancel",
                execution_id=cancel.execution_id,
                attempt=cancel.attempt,
                payload={"cancel": cancel.to_dict()},
                created_at=received_text,
            )
            return cancel

    def acknowledge_cancel(
        self,
        cancel_id: str,
        *,
        worker_id: str,
        service_identity: str,
        acknowledged_at: _typing.Union[datetime, None] = None,
    ) -> RemoteNodeCancelRequest:
        """Record delivery acknowledgement without changing attempt state."""
        _require_identifier("cancel_id", cancel_id)
        acknowledged = _timestamp(acknowledged_at)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._authorized_worker_row(
                connection,
                worker_id=worker_id,
                service_identity=service_identity,
            )
            row = connection.execute(
                "SELECT * FROM remote_cancellations WHERE cancel_id = ?",
                (cancel_id,),
            ).fetchone()
            if row is None:
                raise RemoteRepositoryNotFoundError(
                    f"remote cancellation not found: {cancel_id}"
                )
            attempt = self._get_attempt_row(
                connection,
                row["execution_id"],
                row["attempt"],
            )
            if attempt["assigned_worker_id"] != worker_id:
                raise RemoteWorkerAuthorizationError(
                    "remote cancellation is not assigned to this Worker"
                )
            prior_worker = str(row["acknowledged_worker_id"])
            if prior_worker and prior_worker != worker_id:
                raise RemoteRepositoryConflictError(
                    "remote cancellation was acknowledged by another Worker"
                )
            if not prior_worker:
                connection.execute(
                    """
                    UPDATE remote_cancellations
                    SET acknowledged_at = ?, acknowledged_worker_id = ?
                    WHERE cancel_id = ?
                    """,
                    (acknowledged, worker_id, cancel_id),
                )
            else:
                self._observe_replay("cancel")
            return RemoteNodeCancelRequest.from_dict(json.loads(row["cancel_json"]))

    def get_attempt(self, execution_id: str, attempt: int) -> _typing.Union[RemoteAttemptRecord, None]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM remote_attempts
                WHERE execution_id = ? AND attempt = ?
                """,
                (execution_id, attempt),
            ).fetchone()
            return self._attempt_record(connection, row) if row is not None else None

    def list_statuses(self, execution_id: str, attempt: int) -> _typing.List[RemoteNodeStatus]:
        with self._connect() as connection:
            self._get_attempt_row(connection, execution_id, attempt)
            rows = connection.execute(
                """
                SELECT status_json FROM remote_status_events
                WHERE execution_id = ? AND attempt = ?
                ORDER BY status_sequence
                """,
                (execution_id, attempt),
            ).fetchall()
            return [RemoteNodeStatus.from_json(row["status_json"]) for row in rows]

    def get_worker(self, worker_id: str) -> _typing.Union[RemoteWorkerRecord, None]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM remote_workers WHERE worker_id = ?",
                (worker_id,),
            ).fetchone()
            return self._worker_record(row) if row is not None else None

    def metrics_snapshot(
        self,
        *,
        observed_at: _typing.Union[datetime, None] = None,
        worker_stale_seconds: int = 60,
    ) -> RemoteLedgerMetricsSnapshot:
        """Read queue, Worker, lease, cancellation and outbox gauges atomically."""
        self._require_positive_integer("worker_stale_seconds", worker_stale_seconds)
        now = _utc_datetime(observed_at)
        now_text = _timestamp(now)
        worker_cutoff = _timestamp(now - timedelta(seconds=worker_stale_seconds))
        with self._connect() as connection:
            connection.execute("BEGIN")
            worker_row = connection.execute(
                """
                SELECT
                    COUNT(*) AS registered,
                    COALESCE(SUM(CASE WHEN last_seen_at >= ? THEN 1 ELSE 0 END), 0)
                        AS online,
                    COALESCE(SUM(max_slots), 0) AS capacity,
                    COALESCE(SUM(available_slots), 0) AS available
                FROM remote_workers
                """,
                (worker_cutoff,),
            ).fetchone()
            state_rows = connection.execute(
                """
                SELECT state, COUNT(*) AS amount
                FROM remote_attempts
                GROUP BY state
                """
            ).fetchall()
            lease_row = connection.execute(
                """
                SELECT
                    COALESCE(SUM(CASE
                        WHEN terminal = 0 AND state = ?
                          AND assigned_worker_id <> ''
                          AND claim_expires_at > ? THEN 1 ELSE 0 END), 0)
                        AS queued_claimed,
                    COALESCE(SUM(CASE
                        WHEN terminal = 0 AND state IN (?, ?)
                          AND lease_expires_at > ? THEN 1 ELSE 0 END), 0)
                        AS active_leases,
                    COALESCE(SUM(CASE
                        WHEN terminal = 0 AND state IN (?, ?)
                          AND lease_expires_at <> ''
                          AND lease_expires_at <= ? THEN 1 ELSE 0 END), 0)
                        AS expired_leases,
                    MIN(CASE WHEN terminal = 0 AND state = ? THEN created_at END)
                        AS oldest_queued_at
                FROM remote_attempts
                """,
                (
                    RemoteNodeState.QUEUED.value,
                    now_text,
                    RemoteNodeState.RUNNING.value,
                    RemoteNodeState.CANCELING.value,
                    now_text,
                    RemoteNodeState.RUNNING.value,
                    RemoteNodeState.CANCELING.value,
                    now_text,
                    RemoteNodeState.QUEUED.value,
                ),
            ).fetchone()
            pending_cancellations = int(
                connection.execute(
                    "SELECT COUNT(*) FROM remote_cancellations WHERE acknowledged_at = ''"
                ).fetchone()[0]
            )
            pending_outbox = int(
                connection.execute(
                    "SELECT COUNT(*) FROM remote_outbox WHERE acknowledged_at = ''"
                ).fetchone()[0]
            )
            oldest_queued_at = lease_row["oldest_queued_at"]
            oldest_age = (
                max(
                    0.0,
                    (now - _parse_timestamp(oldest_queued_at, name="created_at")).total_seconds(),
                )
                if oldest_queued_at
                else 0.0
            )
            return RemoteLedgerMetricsSnapshot(
                observed_at=now_text,
                workers_registered=int(worker_row["registered"]),
                workers_online=int(worker_row["online"]),
                worker_slots_capacity=int(worker_row["capacity"]),
                worker_slots_available=int(worker_row["available"]),
                attempts_by_state={
                    str(row["state"]): int(row["amount"]) for row in state_rows
                },
                queued_claimed=int(lease_row["queued_claimed"]),
                active_leases=int(lease_row["active_leases"]),
                expired_leases=int(lease_row["expired_leases"]),
                pending_cancellations=pending_cancellations,
                pending_outbox=pending_outbox,
                oldest_queued_age_seconds=oldest_age,
            )

    def list_expired_leases(
        self,
        *,
        observed_at: _typing.Union[datetime, None] = None,
    ) -> _typing.List[RemoteAttemptRecord]:
        """Return running/canceling leases needing isolation; do not requeue."""
        now_text = _timestamp(observed_at)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM remote_attempts
                WHERE terminal = 0
                  AND state IN (?, ?)
                  AND lease_expires_at <> ''
                  AND lease_expires_at <= ?
                ORDER BY lease_expires_at, execution_id, attempt
                """,
                (
                    RemoteNodeState.RUNNING.value,
                    RemoteNodeState.CANCELING.value,
                    now_text,
                ),
            ).fetchall()
            return [self._attempt_record(connection, row) for row in rows]

    def release_expired_claims(
        self,
        *,
        observed_at: _typing.Union[datetime, None] = None,
    ) -> int:
        """Release only queued claim handshakes that never entered running."""
        now_text = _timestamp(observed_at)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT execution_id, attempt, assigned_worker_id
                FROM remote_attempts
                WHERE terminal = 0 AND state = ?
                  AND assigned_worker_id <> ''
                  AND claim_expires_at <> ''
                  AND claim_expires_at <= ?
                """,
                (RemoteNodeState.QUEUED.value, now_text),
            ).fetchall()
            for row in rows:
                self._release_worker_slot(connection, row["assigned_worker_id"])
                connection.execute(
                    """
                    UPDATE remote_attempts
                    SET assigned_worker_id = '', claim_expires_at = '', updated_at = ?
                    WHERE execution_id = ? AND attempt = ?
                    """,
                    (now_text, row["execution_id"], row["attempt"]),
                )
            return len(rows)

    def fail_isolated_expired_leases(
        self,
        *,
        isolated_worker_ids: Iterable[str],
        isolation_evidence: _typing.Union[Mapping[str, _typing.Dict[str, str]], None] = None,
        observed_at: _typing.Union[datetime, None] = None,
    ) -> _typing.List[RemoteAttemptRecord]:
        """Fence confirmed-isolated Workers and fail only their expired leases."""
        if isinstance(isolated_worker_ids, (str, bytes)):
            raise TypeError("isolated_worker_ids must be an iterable of Worker ids")
        worker_ids = tuple(isolated_worker_ids)
        if not worker_ids:
            return []
        if len(set(worker_ids)) != len(worker_ids):
            raise ValueError("isolated_worker_ids cannot contain duplicates")
        for worker_id in worker_ids:
            _require_identifier("isolated worker_id", worker_id)
        evidence_by_worker = dict(isolation_evidence or {})
        if set(evidence_by_worker) - set(worker_ids):
            raise ValueError("isolation_evidence contains an unconfirmed Worker id")
        for worker_id, evidence in evidence_by_worker.items():
            if not isinstance(evidence, dict) or any(
                not isinstance(name, str) or not isinstance(value, str)
                for name, value in evidence.items()
            ):
                raise ValueError(
                    f"isolation evidence for {worker_id} must contain string fields"
                )
        now = _utc_datetime(observed_at)
        now_text = _timestamp(now)
        placeholders = ",".join("?" for _ in worker_ids)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""
                SELECT * FROM remote_attempts
                WHERE terminal = 0
                  AND state IN (?, ?)
                  AND lease_expires_at <> ''
                  AND lease_expires_at <= ?
                  AND assigned_worker_id IN ({placeholders})
                ORDER BY lease_expires_at, execution_id, attempt
                """,
                (
                    RemoteNodeState.RUNNING.value,
                    RemoteNodeState.CANCELING.value,
                    now_text,
                    *worker_ids,
                ),
            ).fetchall()
            completed = []
            for row in rows:
                task = RemoteNodeTask.from_json(row["task_json"])
                previous = RemoteNodeStatus.from_json(row["latest_status_json"])
                status = RemoteNodeStatus(
                    execution_id=task.execution_id,
                    idempotency_key=task.idempotency_key,
                    attempt=task.attempt,
                    sequence=int(row["max_sequence"]) + 1,
                    state=RemoteNodeState.FAILED,
                    occurred_at=now_text,
                    worker_id=str(row["assigned_worker_id"]),
                    progress=previous.progress,
                    error=RemoteNodeError(
                        code="REMOTE_WORKER_LOST",
                        message="remote Worker lease expired after isolation was confirmed",
                        retryable=True,
                        details={
                            "worker_id": str(row["assigned_worker_id"]),
                            "lease_expires_at": str(row["lease_expires_at"]),
                            "isolation_confirmed": True,
                            **evidence_by_worker.get(
                                str(row["assigned_worker_id"]),
                                {},
                            ),
                        },
                    ),
                )
                status.validate()
                validate_remote_status_for_task(task, status)
                validate_remote_status_progression(previous, status)
                status_json = status.to_json()
                self._insert_status_event(connection, status, status_json, now_text)
                connection.execute(
                    """
                    UPDATE remote_attempts
                    SET state = ?, max_sequence = ?, latest_status_json = ?,
                        claim_expires_at = '', lease_expires_at = '', terminal = 1,
                        updated_at = ?
                    WHERE execution_id = ? AND attempt = ?
                    """,
                    (
                        status.state.value,
                        status.sequence,
                        status_json,
                        now_text,
                        task.execution_id,
                        task.attempt,
                    ),
                )
                self._insert_outbox(
                    connection,
                    dedupe_key=self._status_dedupe_key(status),
                    event_kind="status",
                    execution_id=task.execution_id,
                    attempt=task.attempt,
                    payload={"status": status.to_dict()},
                    created_at=now_text,
                )
                worker_id = str(row["assigned_worker_id"])
                self._release_worker_slot(connection, worker_id)
                connection.execute(
                    """
                    UPDATE remote_cancellations
                    SET acknowledged_at = ?, acknowledged_worker_id = ?
                    WHERE execution_id = ? AND attempt = ?
                      AND acknowledged_at = ''
                    """,
                    (now_text, worker_id, task.execution_id, task.attempt),
                )
                updated = self._get_attempt_row(
                    connection,
                    task.execution_id,
                    task.attempt,
                )
                completed.append(self._attempt_record(connection, updated))
            return completed

    def list_pending_outbox(self, *, limit: int = 100) -> _typing.List[RemoteOutboxEvent]:
        self._require_positive_integer("outbox limit", limit)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM remote_outbox
                WHERE acknowledged_at = ''
                ORDER BY event_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._outbox_event(row) for row in rows]

    def acknowledge_outbox(
        self,
        event_id: int,
        *,
        acknowledged_at: _typing.Union[datetime, None] = None,
    ) -> RemoteOutboxEvent:
        self._require_positive_integer("outbox event_id", event_id)
        acknowledged = _timestamp(acknowledged_at)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM remote_outbox WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None:
                raise RemoteRepositoryNotFoundError(
                    f"remote outbox event not found: {event_id}"
                )
            if not row["acknowledged_at"]:
                connection.execute(
                    """
                    UPDATE remote_outbox SET acknowledged_at = ?
                    WHERE event_id = ?
                    """,
                    (acknowledged, event_id),
                )
                row = connection.execute(
                    "SELECT * FROM remote_outbox WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                assert row is not None
            else:
                self._observe_replay("outbox")
            return self._outbox_event(row)

    def _observe_replay(self, operation: str) -> None:
        observer = self._replay_observer
        if observer is None:
            return
        try:
            observer(operation)
        except Exception:
            # Metrics are intentionally outside the authoritative ledger state.
            return

    def _authorized_worker_row(
        self,
        connection: sqlite3.Connection,
        *,
        worker_id: str,
        service_identity: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM remote_workers WHERE worker_id = ?",
            (worker_id,),
        ).fetchone()
        if row is None:
            raise RemoteRepositoryNotFoundError(f"remote Worker not found: {worker_id}")
        if row["service_identity"] != service_identity:
            raise RemoteWorkerAuthorizationError(
                "remote Worker service identity does not match registration"
            )
        return row

    def _get_attempt_row(
        self,
        connection: sqlite3.Connection,
        execution_id: str,
        attempt: int,
    ) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT * FROM remote_attempts
            WHERE execution_id = ? AND attempt = ?
            """,
            (execution_id, attempt),
        ).fetchone()
        if row is None:
            raise RemoteRepositoryNotFoundError(
                f"remote attempt not found: {execution_id} attempt {attempt}"
            )
        return row

    def _attempt_record(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> RemoteAttemptRecord:
        pending = connection.execute(
            """
            SELECT cancel_json FROM remote_cancellations
            WHERE execution_id = ? AND attempt = ? AND acknowledged_at = ''
            ORDER BY requested_at, rowid
            LIMIT 1
            """,
            (row["execution_id"], row["attempt"]),
        ).fetchone()
        return RemoteAttemptRecord(
            task=RemoteNodeTask.from_json(row["task_json"]),
            task_fingerprint=str(row["task_sha256"]),
            latest_status=RemoteNodeStatus.from_json(row["latest_status_json"]),
            assigned_worker_id=str(row["assigned_worker_id"]),
            claim_expires_at=str(row["claim_expires_at"]),
            lease_expires_at=str(row["lease_expires_at"]),
            pending_cancel=(
                RemoteNodeCancelRequest.from_dict(json.loads(pending["cancel_json"]))
                if pending is not None
                else None
            ),
            terminal=bool(row["terminal"]),
        )

    @staticmethod
    def _worker_record(row: sqlite3.Row) -> RemoteWorkerRecord:
        capabilities = json.loads(row["capabilities_json"])["capabilities"]
        return RemoteWorkerRecord(
            worker_id=str(row["worker_id"]),
            service_identity=str(row["service_identity"]),
            capabilities=tuple(capabilities),
            cpu_cores=int(row["cpu_cores"]),
            memory_mb=int(row["memory_mb"]),
            accelerator_kind=str(row["accelerator_kind"]),
            accelerator_count=int(row["accelerator_count"]),
            max_slots=int(row["max_slots"]),
            available_slots=int(row["available_slots"]),
            last_seen_at=str(row["last_seen_at"]),
        )

    @staticmethod
    def _worker_matches(worker: RemoteWorkerRecord, task: RemoteNodeTask) -> bool:
        requirements = task.requirements
        if not set(requirements.capabilities).issubset(worker.capabilities):
            return False
        if requirements.cpu_cores > worker.cpu_cores:
            return False
        if requirements.memory_mb > worker.memory_mb:
            return False
        if requirements.accelerator_count == 0:
            return True
        return (
            requirements.accelerator_kind == worker.accelerator_kind
            and requirements.accelerator_count <= worker.accelerator_count
        )

    @staticmethod
    def _validate_authoritative_lease(
        task: RemoteNodeTask,
        status: RemoteNodeStatus,
        received_at: datetime,
    ) -> None:
        expires = _parse_timestamp(
            status.lease_expires_at,
            name="lease_expires_at",
        )
        if expires <= received_at:
            raise RemoteRepositoryConflictError(
                "remote Worker lease must expire after server receipt time"
            )
        latest_allowed = received_at + timedelta(seconds=task.lease_seconds + 1)
        if expires > latest_allowed:
            raise RemoteRepositoryConflictError(
                "remote Worker lease exceeds the server-authoritative lease window"
            )

    @staticmethod
    def _release_worker_slot(connection: sqlite3.Connection, worker_id: str) -> None:
        if not worker_id:
            return
        connection.execute(
            """
            UPDATE remote_workers
            SET available_slots = MIN(max_slots, available_slots + 1)
            WHERE worker_id = ?
            """,
            (worker_id,),
        )

    @staticmethod
    def _insert_status_event(
        connection: sqlite3.Connection,
        status: RemoteNodeStatus,
        status_json: str,
        received_at: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO remote_status_events (
                execution_id, attempt, status_sequence,
                status_json, status_sha256, received_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                status.execution_id,
                status.attempt,
                status.sequence,
                status_json,
                _sha256(status_json),
                received_at,
            ),
        )

    @staticmethod
    def _insert_outbox(
        connection: sqlite3.Connection,
        *,
        dedupe_key: str,
        event_kind: str,
        execution_id: str,
        attempt: int,
        payload: _typing.Dict[str, Any],
        created_at: str,
    ) -> None:
        connection.execute(
            """
            INSERT INTO remote_outbox (
                dedupe_key, event_kind, execution_id, attempt,
                payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                dedupe_key,
                event_kind,
                execution_id,
                attempt,
                _json_dump(payload),
                created_at,
            ),
        )

    @staticmethod
    def _status_dedupe_key(status: RemoteNodeStatus) -> str:
        return f"status:{status.execution_id}:{status.attempt}:{status.sequence}"

    @staticmethod
    def _outbox_event(row: sqlite3.Row) -> RemoteOutboxEvent:
        return RemoteOutboxEvent(
            event_id=int(row["event_id"]),
            event_kind=str(row["event_kind"]),
            execution_id=str(row["execution_id"]),
            attempt=int(row["attempt"]),
            payload=json.loads(row["payload_json"]),
            created_at=str(row["created_at"]),
            acknowledged_at=str(row["acknowledged_at"]),
        )

    @staticmethod
    def _require_positive_integer(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"remote repository {name} must be a positive integer")

    @staticmethod
    def _require_nonnegative_integer(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"remote repository {name} must be a nonnegative integer")
