"""Worker-local receipt and acknowledgement ledger for remote attempts.

The dispatcher ledger is authoritative for scheduling.  This separate SQLite
database belongs to one Worker instance and exists only to make claim receipt,
status delivery, cancellation acknowledgement, and restart recovery durable.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import typing as _typing
from dataclasses import dataclass
from pathlib import Path

from dsnnml.service.remote_execution_client import RemoteClaim
from dsnnml.service.remote_execution_protocol import (
    REMOTE_TERMINAL_STATES,
    RemoteNodeCancelRequest,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    validate_remote_cancel_for_task,
    validate_remote_status_for_task,
    validate_remote_status_progression,
)

_SCHEMA_VERSION = 1


def _sha256(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RemoteWorkerAttemptReceipt:
    """Durable local view of one attempt assigned to this Worker."""

    task: RemoteNodeTask
    task_fingerprint: str
    last_sequence: int
    latest_status: _typing.Union[RemoteNodeStatus, None]
    terminal: bool
    reconciled: bool


@dataclass(frozen=True)
class RemoteWorkerPendingStatus:
    """One status body persisted before a network delivery attempt."""

    status: RemoteNodeStatus
    acknowledged: bool


class RemoteWorkerRepositoryConflictError(ValueError):
    """A durable Worker identity or sequence was reused inconsistently."""


class RemoteWorkerReceiptRepository:
    """SQLite receipt log owned by exactly one configured Worker id."""

    def __init__(self, state_dir: _typing.Union[str, Path], *, worker_id: str) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("remote Worker receipt repository worker_id is required")
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if not self.state_dir.is_dir():
            raise ValueError("remote Worker state_dir must be a directory")
        self.worker_id = worker_id
        self.db_path = self.state_dir / "remote_worker_receipts.sqlite3"
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > _SCHEMA_VERSION:
                raise RuntimeError(
                    "remote Worker receipt schema is newer than this runtime supports"
                )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS worker_identity (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    worker_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS worker_attempts (
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    task_json TEXT NOT NULL,
                    task_sha256 TEXT NOT NULL,
                    task_fingerprint TEXT NOT NULL,
                    last_sequence INTEGER NOT NULL,
                    latest_status_json TEXT NOT NULL DEFAULT '',
                    terminal INTEGER NOT NULL DEFAULT 0 CHECK (terminal IN (0, 1)),
                    reconciled INTEGER NOT NULL DEFAULT 0 CHECK (reconciled IN (0, 1)),
                    PRIMARY KEY (execution_id, attempt)
                );
                CREATE TABLE IF NOT EXISTS worker_status_outbox (
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    sequence INTEGER NOT NULL,
                    status_json TEXT NOT NULL,
                    status_sha256 TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                        CHECK (acknowledged IN (0, 1)),
                    PRIMARY KEY (execution_id, attempt, sequence),
                    FOREIGN KEY (execution_id, attempt)
                        REFERENCES worker_attempts(execution_id, attempt)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS ix_worker_status_pending
                    ON worker_status_outbox(acknowledged, execution_id, attempt, sequence);
                CREATE TABLE IF NOT EXISTS worker_cancellations (
                    cancel_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    cancel_json TEXT NOT NULL,
                    cancel_sha256 TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                        CHECK (acknowledged IN (0, 1)),
                    FOREIGN KEY (execution_id, attempt)
                        REFERENCES worker_attempts(execution_id, attempt)
                        ON DELETE CASCADE
                );
                """
            )
            row = connection.execute(
                "SELECT worker_id FROM worker_identity WHERE singleton = 1"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO worker_identity (singleton, worker_id) VALUES (1, ?)",
                    (self.worker_id,),
                )
            elif row["worker_id"] != self.worker_id:
                raise RemoteWorkerRepositoryConflictError(
                    "remote Worker state directory belongs to a different worker_id"
                )
            connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    def accept_claim(self, claim: RemoteClaim) -> RemoteWorkerAttemptReceipt:
        """Persist a claimed task before materialization or execution starts."""
        if claim.assigned_worker_id != self.worker_id:
            raise RemoteWorkerRepositoryConflictError(
                "remote claim is assigned to a different Worker"
            )
        task = claim.task
        task.validate()
        task_json = task.to_json()
        task_sha256 = _sha256(task_json)
        if task_sha256 != claim.task_fingerprint:
            raise RemoteWorkerRepositoryConflictError(
                "remote claim task fingerprint does not match its body"
            )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT * FROM worker_attempts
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
                if (
                    not same_identity
                    or existing["task_json"] != task_json
                    or existing["task_fingerprint"] != claim.task_fingerprint
                ):
                    raise RemoteWorkerRepositoryConflictError(
                        "remote Worker attempt identity was reused with a different task"
                    )
                return self._receipt(existing)
            connection.execute(
                """
                INSERT INTO worker_attempts (
                    execution_id, attempt, idempotency_key, task_json,
                    task_sha256, task_fingerprint, last_sequence
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    task.execution_id,
                    task.attempt,
                    task.idempotency_key,
                    task_json,
                    task_sha256,
                    claim.task_fingerprint,
                ),
            )
            row = self._attempt_row(connection, task.execution_id, task.attempt)
            return self._receipt(row)

    def stage_status(self, status: RemoteNodeStatus) -> RemoteWorkerPendingStatus:
        """Store an immutable status body before sending it to the dispatcher."""
        status.validate()
        status_json = status.to_json()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._attempt_row(connection, status.execution_id, status.attempt)
            task = RemoteNodeTask.from_json(row["task_json"])
            validate_remote_status_for_task(task, status)
            duplicate = connection.execute(
                """
                SELECT * FROM worker_status_outbox
                WHERE execution_id = ? AND attempt = ? AND sequence = ?
                """,
                (status.execution_id, status.attempt, status.sequence),
            ).fetchone()
            if duplicate is not None:
                if duplicate["status_json"] != status_json:
                    raise RemoteWorkerRepositoryConflictError(
                        "remote Worker status sequence was reused with a different body"
                    )
                return RemoteWorkerPendingStatus(
                    status=RemoteNodeStatus.from_json(duplicate["status_json"]),
                    acknowledged=bool(duplicate["acknowledged"]),
                )
            if bool(row["terminal"]):
                raise RemoteWorkerRepositoryConflictError(
                    "remote Worker terminal attempt cannot accept another status"
                )
            expected_sequence = int(row["last_sequence"]) + 1
            if status.sequence != expected_sequence:
                raise RemoteWorkerRepositoryConflictError(
                    f"remote Worker status sequence must be {expected_sequence}"
                )
            latest_json = str(row["latest_status_json"])
            if latest_json:
                validate_remote_status_progression(
                    RemoteNodeStatus.from_json(latest_json),
                    status,
                )
            elif status.state not in {
                RemoteNodeState.RUNNING,
                RemoteNodeState.CANCELING,
                RemoteNodeState.CANCELED,
                RemoteNodeState.FAILED,
                RemoteNodeState.TIMED_OUT,
            }:
                raise RemoteWorkerRepositoryConflictError(
                    "remote Worker first status cannot remain queued"
                )
            connection.execute(
                """
                INSERT INTO worker_status_outbox (
                    execution_id, attempt, sequence, status_json, status_sha256
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    status.execution_id,
                    status.attempt,
                    status.sequence,
                    status_json,
                    _sha256(status_json),
                ),
            )
            connection.execute(
                """
                UPDATE worker_attempts
                SET last_sequence = ?, latest_status_json = ?, terminal = ?
                WHERE execution_id = ? AND attempt = ?
                """,
                (
                    status.sequence,
                    status_json,
                    int(status.state in REMOTE_TERMINAL_STATES),
                    status.execution_id,
                    status.attempt,
                ),
            )
            return RemoteWorkerPendingStatus(status=status, acknowledged=False)

    def acknowledge_status(
        self,
        status: RemoteNodeStatus,
        *,
        accepted_sequence: int,
    ) -> None:
        """Commit the server acknowledgement for an exactly persisted body."""
        if accepted_sequence < status.sequence:
            raise RemoteWorkerRepositoryConflictError(
                "remote status acknowledgement is behind the delivered sequence"
            )
        status_json = status.to_json()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT * FROM worker_status_outbox
                WHERE execution_id = ? AND attempt = ? AND sequence = ?
                """,
                (status.execution_id, status.attempt, status.sequence),
            ).fetchone()
            if row is None or row["status_json"] != status_json:
                raise RemoteWorkerRepositoryConflictError(
                    "remote status acknowledgement has no matching local body"
                )
            connection.execute(
                """
                UPDATE worker_status_outbox SET acknowledged = 1
                WHERE execution_id = ? AND attempt = ? AND sequence = ?
                """,
                (status.execution_id, status.attempt, status.sequence),
            )

    def pending_statuses(self) -> _typing.Tuple[RemoteWorkerPendingStatus, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM worker_status_outbox
                WHERE acknowledged = 0
                ORDER BY execution_id, attempt, sequence
                """
            ).fetchall()
            return tuple(
                RemoteWorkerPendingStatus(
                    status=RemoteNodeStatus.from_json(row["status_json"]),
                    acknowledged=False,
                )
                for row in rows
            )

    def record_cancel(self, cancel: RemoteNodeCancelRequest) -> None:
        """Persist a cancellation command before acknowledging or acting on it."""
        cancel.validate()
        cancel_json = json.dumps(
            cancel.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            attempt = self._attempt_row(connection, cancel.execution_id, cancel.attempt)
            validate_remote_cancel_for_task(
                RemoteNodeTask.from_json(attempt["task_json"]),
                cancel,
            )
            existing = connection.execute(
                "SELECT * FROM worker_cancellations WHERE cancel_id = ?",
                (cancel.cancel_id,),
            ).fetchone()
            if existing is not None:
                if existing["cancel_json"] != cancel_json:
                    raise RemoteWorkerRepositoryConflictError(
                        "remote cancel_id was reused with a different body"
                    )
                return
            connection.execute(
                """
                INSERT INTO worker_cancellations (
                    cancel_id, execution_id, attempt, cancel_json, cancel_sha256
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    cancel.cancel_id,
                    cancel.execution_id,
                    cancel.attempt,
                    cancel_json,
                    _sha256(cancel_json),
                ),
            )

    def pending_cancellations(self) -> _typing.Tuple[RemoteNodeCancelRequest, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT cancel_json FROM worker_cancellations
                WHERE acknowledged = 0 ORDER BY cancel_id
                """
            ).fetchall()
            return tuple(
                RemoteNodeCancelRequest.from_dict(json.loads(row["cancel_json"]))
                for row in rows
            )

    def acknowledge_cancel(self, cancel_id: str) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            updated = connection.execute(
                """
                UPDATE worker_cancellations SET acknowledged = 1
                WHERE cancel_id = ?
                """,
                (cancel_id,),
            )
            if updated.rowcount != 1:
                raise RemoteWorkerRepositoryConflictError(
                    "remote cancellation acknowledgement is not locally recorded"
                )

    def active_attempts(self) -> _typing.Tuple[RemoteWorkerAttemptReceipt, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM worker_attempts
                WHERE terminal = 0 AND reconciled = 0
                ORDER BY execution_id, attempt
                """
            ).fetchall()
            return tuple(self._receipt(row) for row in rows)

    def unreconciled_attempts(self) -> _typing.Tuple[RemoteWorkerAttemptReceipt, ...]:
        """Return every receipt not yet proven terminal by the dispatcher."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM worker_attempts
                WHERE reconciled = 0
                ORDER BY execution_id, attempt
                """
            ).fetchall()
            return tuple(self._receipt(row) for row in rows)

    def mark_reconciled(self, execution_id: str, attempt: int) -> None:
        """Close a local receipt after the dispatcher proves it is terminal."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._attempt_row(connection, execution_id, attempt)
            connection.execute(
                """
                UPDATE worker_attempts SET reconciled = 1
                WHERE execution_id = ? AND attempt = ?
                """,
                (execution_id, attempt),
            )

    def get_attempt(
        self,
        execution_id: str,
        attempt: int,
    ) -> _typing.Union[RemoteWorkerAttemptReceipt, None]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM worker_attempts
                WHERE execution_id = ? AND attempt = ?
                """,
                (execution_id, attempt),
            ).fetchone()
            return self._receipt(row) if row is not None else None

    @staticmethod
    def _attempt_row(
        connection: sqlite3.Connection,
        execution_id: str,
        attempt: int,
    ) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT * FROM worker_attempts
            WHERE execution_id = ? AND attempt = ?
            """,
            (execution_id, attempt),
        ).fetchone()
        if row is None:
            raise RemoteWorkerRepositoryConflictError(
                f"remote Worker attempt is not recorded: {execution_id} attempt {attempt}"
            )
        return row

    @staticmethod
    def _receipt(row: sqlite3.Row) -> RemoteWorkerAttemptReceipt:
        latest_json = str(row["latest_status_json"])
        return RemoteWorkerAttemptReceipt(
            task=RemoteNodeTask.from_json(row["task_json"]),
            task_fingerprint=str(row["task_fingerprint"]),
            last_sequence=int(row["last_sequence"]),
            latest_status=(RemoteNodeStatus.from_json(latest_json) if latest_json else None),
            terminal=bool(row["terminal"]),
            reconciled=bool(row["reconciled"]),
        )
