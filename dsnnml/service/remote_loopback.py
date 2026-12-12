"""Local-only remote execution loopback for protocol and failure testing.

This module joins the remote protocol, artifact materializer, and existing
``NodeRunnerRegistry`` without registering a production ``remote`` backend.
It is deliberately synchronous and uses deterministic fault injection for
lease loss and hard timeout; production transport, heartbeat, persistence,
authentication, and process isolation remain out of scope.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
import typing as _typing
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.remote_artifact_materializer import (
    RemoteArtifactMaterializer,
    RemoteArtifactStore,
    RemoteMaterializationError,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeError,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    validate_remote_cancel_for_task,
    validate_remote_status_for_task,
    validate_remote_status_progression,
)

_CHUNK_SIZE = 1024 * 1024
_SHA256 = re.compile(r"sha256:([0-9a-fA-F]{64})")


class LoopbackArtifactStore(RemoteArtifactStore):
    """Content-safe local store addressed through ``loopback://`` URIs."""

    def __init__(self, root: _typing.Union[str, Path]) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        if not self._root.is_dir():
            raise ValueError("loopback artifact root must be a directory")
        self._lock = threading.RLock()
        self._fail_read = False
        self._fail_publish = False

    @property
    def root(self) -> Path:
        return self._root

    def fail_next_read(self) -> None:
        with self._lock:
            self._fail_read = True

    def fail_next_publish(self) -> None:
        with self._lock:
            self._fail_publish = True

    def seed_bytes(self, uri: str, payload: bytes) -> str:
        """Create one immutable input object and return its SHA-256 checksum."""
        if not isinstance(payload, bytes):
            raise TypeError("loopback artifact payload must be bytes")
        checksum = f"sha256:{hashlib.sha256(payload).hexdigest()}"
        path = self._object_path(uri)
        with self._lock:
            if path.exists():
                if self._sha256(path) != checksum:
                    raise ValueError("loopback artifact URI already contains different content")
                return checksum
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
            try:
                with temporary.open("xb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return checksum

    def open_reader(self, uri: str):
        path = self._object_path(uri)
        with self._lock:
            if self._fail_read:
                self._fail_read = False
                raise OSError("injected loopback artifact read failure")
            if not path.is_file():
                raise FileNotFoundError("loopback artifact does not exist")
            return path.open("rb")

    def publish_file(
        self,
        source: Path,
        destination_uri: str,
        *,
        checksum: str,
    ) -> None:
        match = _SHA256.fullmatch(checksum)
        if match is None:
            raise ValueError("loopback publication checksum must be SHA-256")
        source = Path(source).resolve(strict=True)
        if not source.is_file():
            raise ValueError("loopback publication source must be a file")
        if self._sha256(source) != f"sha256:{match.group(1).lower()}":
            raise ValueError("loopback publication source checksum mismatch")
        destination = self._object_path(destination_uri)
        with self._lock:
            if self._fail_publish:
                self._fail_publish = False
                raise OSError("injected loopback artifact publication failure")
            if destination.exists():
                if self._sha256(destination).lower() != checksum.lower():
                    raise ValueError("loopback immutable artifact collision")
                return
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(
                f".{destination.name}.{uuid.uuid4().hex}.part"
            )
            try:
                digest = hashlib.sha256()
                with source.open("rb") as source_stream, temporary.open("xb") as target:
                    for chunk in iter(lambda: source_stream.read(_CHUNK_SIZE), b""):
                        target.write(chunk)
                        digest.update(chunk)
                    target.flush()
                    os.fsync(target.fileno())
                if digest.hexdigest().lower() != match.group(1).lower():
                    raise ValueError("loopback copied artifact checksum mismatch")
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)

    def read_bytes(self, uri: str) -> bytes:
        with self.open_reader(uri) as stream:
            return stream.read()

    def contains(self, uri: str) -> bool:
        return self._object_path(uri).is_file()

    def _object_path(self, uri: str) -> Path:
        if not isinstance(uri, str) or not uri.strip():
            raise ValueError("loopback artifact URI is required")
        parsed = urlparse(uri)
        if parsed.scheme.lower() != "loopback" or not (parsed.netloc or parsed.path):
            raise ValueError("loopback artifact URI must use the loopback scheme")
        digest = hashlib.sha256(uri.encode()).hexdigest()
        return self._root / digest[:2] / digest

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"


@dataclass(frozen=True)
class LoopbackExecutionFaults:
    """Deterministic failures used to prove terminal-state semantics."""

    lose_lease_before_runner: bool = False
    timeout_before_runner: bool = False

    def validate(self) -> None:
        if not isinstance(self.lose_lease_before_runner, bool):
            raise TypeError("loopback lose_lease_before_runner must be a boolean")
        if not isinstance(self.timeout_before_runner, bool):
            raise TypeError("loopback timeout_before_runner must be a boolean")
        if self.lose_lease_before_runner and self.timeout_before_runner:
            raise ValueError("loopback can inject only one terminal fault per attempt")


@dataclass(frozen=True)
class LoopbackExecutionRecord:
    """Immutable status history for one completed loopback attempt."""

    task_fingerprint: str
    statuses: _typing.Tuple[RemoteNodeStatus, ...]

    @property
    def terminal(self) -> RemoteNodeStatus:
        if not self.statuses:
            raise ValueError("loopback execution record has no statuses")
        return self.statuses[-1]


@dataclass(frozen=True)
class _StoredAttempt:
    task_json: str
    record: LoopbackExecutionRecord


class LoopbackRemoteWorker:
    """Execute one remote attempt locally while honoring its protocol boundary."""

    def __init__(
        self,
        registry: NodeRunnerRegistry,
        materializer: RemoteArtifactMaterializer,
        *,
        worker_id: str = "loopback-worker-1",
        clock: _typing.Union[Callable[[], datetime], None] = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError("loopback worker_id is required")
        self._registry = registry
        self._materializer = materializer
        self._worker_id = worker_id
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic
        self._attempts: _typing.Dict[_typing.Tuple[str, str, int], _StoredAttempt] = {}
        self._lock = threading.RLock()

    def execute(
        self,
        task: RemoteNodeTask,
        *,
        cancel_request: _typing.Union[RemoteNodeCancelRequest, None] = None,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
        faults: _typing.Union[LoopbackExecutionFaults, None] = None,
    ) -> LoopbackExecutionRecord:
        task.validate()
        selected_faults = faults or LoopbackExecutionFaults()
        selected_faults.validate()
        if cancel_request is not None:
            validate_remote_cancel_for_task(task, cancel_request)
        task_json = task.to_json()
        fingerprint = hashlib.sha256(task_json.encode()).hexdigest()
        key = (task.execution_id, task.idempotency_key, task.attempt)
        with self._lock:
            stored = self._attempts.get(key)
            if stored is not None:
                if stored.task_json != task_json:
                    raise ValueError(
                        "loopback attempt identity was reused with a different task"
                    )
                return stored.record
            record = self._execute_once(
                task,
                fingerprint=fingerprint,
                cancel_request=cancel_request,
                cancellation_token=cancellation_token,
                faults=selected_faults,
            )
            self._attempts[key] = _StoredAttempt(task_json=task_json, record=record)
            return record

    def get(
        self,
        execution_id: str,
        idempotency_key: str,
        attempt: int,
    ) -> _typing.Union[LoopbackExecutionRecord, None]:
        with self._lock:
            stored = self._attempts.get((execution_id, idempotency_key, attempt))
            return stored.record if stored is not None else None

    def _execute_once(
        self,
        task: RemoteNodeTask,
        *,
        fingerprint: str,
        cancel_request: _typing.Union[RemoteNodeCancelRequest, None],
        cancellation_token: _typing.Union[CancellationToken, None],
        faults: LoopbackExecutionFaults,
    ) -> LoopbackExecutionRecord:
        statuses = []

        def append_status(
            state: RemoteNodeState,
            *,
            progress: float,
            result=None,
            error: _typing.Union[RemoteNodeError, None] = None,
            cancel_safe_point: str = "",
            leased: bool = False,
        ) -> None:
            now = self._aware_now()
            status = RemoteNodeStatus(
                execution_id=task.execution_id,
                idempotency_key=task.idempotency_key,
                attempt=task.attempt,
                sequence=len(statuses) + 1,
                state=state,
                occurred_at=now.isoformat(),
                worker_id=self._worker_id if state is not RemoteNodeState.QUEUED else "",
                progress=progress,
                lease_expires_at=(
                    (now + timedelta(seconds=task.lease_seconds)).isoformat()
                    if leased
                    else ""
                ),
                result=result,
                error=error,
                cancel_safe_point=cancel_safe_point,
            )
            validate_remote_status_for_task(task, status)
            if statuses:
                validate_remote_status_progression(statuses[-1], status)
            statuses.append(status)

        append_status(RemoteNodeState.QUEUED, progress=0.0)
        token = cancellation_token or CancellationToken()
        if cancel_request is not None:
            token.request(cancel_request.reason)
        if token.is_requested:
            append_status(RemoteNodeState.CANCELING, progress=0.0, leased=True)
            append_status(
                RemoteNodeState.CANCELED,
                progress=0.0,
                cancel_safe_point="loopback_before_materialization",
            )
            return LoopbackExecutionRecord(fingerprint, tuple(statuses))

        append_status(RemoteNodeState.RUNNING, progress=0.05, leased=True)
        if faults.lose_lease_before_runner:
            append_status(
                RemoteNodeState.FAILED,
                progress=0.05,
                error=RemoteNodeError(
                    code="REMOTE_WORKER_LOST",
                    message="loopback Worker lease expired before Runner execution",
                    retryable=True,
                    details={"phase": "before_runner"},
                ),
            )
            return LoopbackExecutionRecord(fingerprint, tuple(statuses))
        if faults.timeout_before_runner:
            append_status(
                RemoteNodeState.TIMED_OUT,
                progress=0.05,
                error=RemoteNodeError(
                    code="REMOTE_TIMEOUT",
                    message="loopback remote attempt reached its hard timeout",
                    retryable=False,
                    details={"phase": "before_runner"},
                ),
            )
            return LoopbackExecutionRecord(fingerprint, tuple(statuses))

        materialized = None
        remote_result = None
        failure_state = None
        failure_error = None
        cancel_safe_point = ""
        started_at = self._monotonic()
        try:
            materialized = self._materializer.materialize(task)
            token.raise_if_requested("loopback_before_runner")
            result = self._registry.execute_request(
                materialized.request,
                cancellation_token=token,
            )
            if self._monotonic() - started_at >= task.timeout_seconds:
                failure_state = RemoteNodeState.TIMED_OUT
                failure_error = RemoteNodeError(
                    code="REMOTE_TIMEOUT",
                    message="loopback remote attempt reached its hard timeout",
                    retryable=False,
                    details={"phase": "runner"},
                )
            else:
                remote_result = self._materializer.publish_result(materialized, result)
        except CancellationRequested as exc:
            failure_state = RemoteNodeState.CANCELED
            cancel_safe_point = exc.safe_point or "loopback_runner"
        except RemoteMaterializationError as exc:
            failure_state = RemoteNodeState.FAILED
            failure_error = exc.to_remote_error()
        except Exception as exc:  # noqa: BLE001 - boundary maps stable error
            failure_state = RemoteNodeState.FAILED
            cause = exc.cause if isinstance(exc, NodeExecutionError) else exc
            failure_error = RemoteNodeError(
                code="REMOTE_EXECUTION_FAILED",
                message="loopback node Runner execution failed",
                retryable=False,
                details={
                    "phase": "runner",
                    "exception_type": type(cause).__name__,
                },
            )
        finally:
            if materialized is not None:
                try:
                    self._materializer.cleanup(materialized)
                except Exception:  # noqa: BLE001 - cleanup failure replaces success
                    remote_result = None
                    failure_state = RemoteNodeState.FAILED
                    failure_error = RemoteNodeError(
                        code="REMOTE_MATERIALIZATION_FAILED",
                        message="loopback Worker workspace cleanup failed",
                        retryable=False,
                        details={"phase": "workspace_cleanup"},
                    )
                    cancel_safe_point = ""

        if failure_state is RemoteNodeState.CANCELED:
            append_status(RemoteNodeState.CANCELING, progress=0.5, leased=True)
            append_status(
                RemoteNodeState.CANCELED,
                progress=0.5,
                cancel_safe_point=cancel_safe_point,
            )
        elif failure_state is not None:
            assert failure_error is not None
            append_status(failure_state, progress=0.5, error=failure_error)
        else:
            assert remote_result is not None
            append_status(
                RemoteNodeState.SUCCEEDED,
                progress=1.0,
                result=remote_result,
            )
        return LoopbackExecutionRecord(fingerprint, tuple(statuses))

    def _aware_now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("loopback clock must return a timezone-aware datetime")
        return value
