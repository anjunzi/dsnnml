"""Recoverable single-slot production Worker for remote node execution.

This daemon-side orchestrator is intentionally not registered as a public
``NodeExecutionBackend``.  It pulls private claims, records every receipt and
outbound status locally, runs one materialized request in a supervised child
process, and reconciles ambiguous delivery after restart.
"""

from __future__ import annotations

import math
import threading
import time
import typing as _typing
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Protocol

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import (
    NodeProcessExecutor,
    NodeWorkerTimeoutError,
)
from dsnnml.service.remote_artifact_materializer import (
    RemoteArtifactMaterializer,
    RemoteMaterializationError,
)
from dsnnml.service.remote_execution_client import (
    RemoteClaim,
    RemoteRegistrationAcknowledgement,
    RemoteStatusAcknowledgement,
    RemoteTransportError,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeError,
    RemoteNodeResult,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
)
from dsnnml.service.remote_execution_repository import RemoteAttemptRecord
from dsnnml.service.remote_worker_repository import (
    RemoteWorkerAttemptReceipt,
    RemoteWorkerReceiptRepository,
    RemoteWorkerRepositoryConflictError,
)

_WORKER_SHUTDOWN_REASON = "remote Worker shutdown"


class RemoteWorkerControlClient(Protocol):
    worker_id: str

    def register_worker(self, **kwargs) -> RemoteRegistrationAcknowledgement: ...

    def poll_claim(self, **kwargs) -> _typing.Union[RemoteClaim, None]: ...

    def report_status(
        self,
        status: RemoteNodeStatus,
        **kwargs,
    ) -> RemoteStatusAcknowledgement: ...

    def get_attempt(
        self,
        execution_id: str,
        attempt: int,
        **kwargs,
    ) -> RemoteAttemptRecord: ...

    def acknowledge_cancel(self, cancel_id: str, **kwargs): ...


@dataclass(frozen=True)
class ProductionRemoteWorkerConfig:
    """Static declaration and conservative single-slot runtime controls."""

    runtime_version: str
    capabilities: _typing.Tuple[str, ...]
    cpu_cores: int
    memory_mb: int
    accelerator_kind: str = ""
    accelerator_count: int = 0
    max_slots: int = 1
    claim_wait_seconds: int = 20
    claim_seconds: int = 10
    cancel_grace_seconds: float = 30.0
    reconnect_delay_seconds: float = 2.0

    def validate(self) -> None:
        if not isinstance(self.runtime_version, str) or not self.runtime_version.strip():
            raise ValueError("remote Worker runtime_version is required")
        if not self.capabilities or any(
            not isinstance(item, str) or not item.strip() for item in self.capabilities
        ):
            raise ValueError("remote Worker capabilities cannot be empty")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("remote Worker capabilities contain duplicates")
        for name, value in {
            "cpu_cores": self.cpu_cores,
            "memory_mb": self.memory_mb,
            "max_slots": self.max_slots,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"remote Worker {name} must be a positive integer")
        if self.max_slots != 1:
            raise ValueError("R4.3 production Worker supports exactly one execution slot")
        if (
            not isinstance(self.accelerator_count, int)
            or isinstance(self.accelerator_count, bool)
            or self.accelerator_count < 0
        ):
            raise ValueError("remote Worker accelerator_count cannot be negative")
        if bool(self.accelerator_kind.strip()) != (self.accelerator_count > 0):
            raise ValueError(
                "remote Worker accelerator_kind and accelerator_count must be configured together"
            )
        for name, value in {
            "claim_wait_seconds": self.claim_wait_seconds,
            "claim_seconds": self.claim_seconds,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 30:
                raise ValueError(f"remote Worker {name} must be between 1 and 30")
        for name, value in {
            "cancel_grace_seconds": self.cancel_grace_seconds,
            "reconnect_delay_seconds": self.reconnect_delay_seconds,
        }.items():
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value <= 0
                or not math.isfinite(value)
            ):
                raise ValueError(f"remote Worker {name} must be finite and positive")


@dataclass(frozen=True)
class RemoteWorkerCycleResult:
    """Small daemon-loop result suitable for counters and tests."""

    claimed: bool = False
    executed: bool = False
    recovered: bool = False


class ProductionRemoteWorker:
    """Execute remote attempts with durable replay and child-process isolation."""

    def __init__(
        self,
        client: RemoteWorkerControlClient,
        receipts: RemoteWorkerReceiptRepository,
        materializer: RemoteArtifactMaterializer,
        registry_factory: Callable[[str], NodeRunnerRegistry],
        config: ProductionRemoteWorkerConfig,
        *,
        process_executor_factory: _typing.Union[Callable[[RemoteNodeTask], NodeProcessExecutor], None] = None,
        clock: _typing.Union[Callable[[], datetime], None] = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        config.validate()
        if client.worker_id != receipts.worker_id:
            raise ValueError("remote Worker client and receipt worker_id must match")
        self._client = client
        self._receipts = receipts
        self._materializer = materializer
        self._registry_factory = registry_factory
        self._config = config
        self._process_executor_factory = (
            process_executor_factory or self._default_process_executor
        )
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._monotonic = monotonic
        self._heartbeat_seconds = min(config.claim_seconds, 20)
        self._server_clock_offset = timedelta(0)
        self._cycle_lock = threading.Lock()

    @property
    def worker_id(self) -> str:
        return self._client.worker_id

    def run_once(
        self,
        stop_event: _typing.Union[threading.Event, None] = None,
    ) -> RemoteWorkerCycleResult:
        """Recover local receipts, then claim and execute at most one attempt."""
        if stop_event is not None and not isinstance(stop_event, threading.Event):
            raise TypeError("remote Worker stop_event must be threading.Event")
        if not self._cycle_lock.acquire(blocking=False):
            raise RuntimeError("remote Worker run_once is already active")
        try:
            unresolved = self._receipts.unreconciled_attempts()
            self._register(available_slots=0 if unresolved else 1)
            self._drain_pending_cancellations()
            self._drain_pending_statuses()
            receipt, recovered = self._recover_one()
            if receipt is not None:
                if stop_event is not None and stop_event.is_set():
                    return RemoteWorkerCycleResult(recovered=recovered)
                self._execute_receipt(receipt, stop_event=stop_event)
                return RemoteWorkerCycleResult(executed=True, recovered=recovered)

            claim = self._client.poll_claim(
                capabilities=self._config.capabilities,
                available_slots=1,
                wait_seconds=self._config.claim_wait_seconds,
                claim_seconds=self._config.claim_seconds,
            )
            if claim is None:
                return RemoteWorkerCycleResult(recovered=recovered)
            self._synchronize_clock(claim.server_time)
            receipt = self._receipts.accept_claim(claim)
            if stop_event is not None and stop_event.is_set():
                return RemoteWorkerCycleResult(claimed=True, recovered=recovered)
            self._execute_receipt(receipt, stop_event=stop_event)
            return RemoteWorkerCycleResult(claimed=True, executed=True, recovered=recovered)
        finally:
            self._cycle_lock.release()

    def run_forever(self, stop_event: threading.Event) -> None:
        """Run daemon cycles until requested to stop, backing off only on transport loss."""
        if not isinstance(stop_event, threading.Event):
            raise TypeError("remote Worker stop_event must be threading.Event")
        while not stop_event.is_set():
            try:
                self.run_once(stop_event=stop_event)
            except RemoteTransportError:
                stop_event.wait(self._config.reconnect_delay_seconds)

    def _register(self, *, available_slots: int) -> None:
        acknowledgement = self._client.register_worker(
            runtime_version=self._config.runtime_version,
            capabilities=self._config.capabilities,
            cpu_cores=self._config.cpu_cores,
            memory_mb=self._config.memory_mb,
            accelerator_kind=self._config.accelerator_kind,
            accelerator_count=self._config.accelerator_count,
            max_slots=self._config.max_slots,
            available_slots=available_slots,
        )
        self._heartbeat_seconds = max(
            1,
            min(
                acknowledgement.heartbeat_seconds,
                self._config.claim_seconds,
            ),
        )
        self._synchronize_clock(acknowledgement.server_time)

    def _drain_pending_statuses(
        self,
        cancellation_token: _typing.Union[CancellationToken, None] = None,
    ) -> None:
        for pending in self._receipts.pending_statuses():
            acknowledgement = self._client.report_status(pending.status)
            self._synchronize_clock(acknowledgement.server_time)
            self._receipts.acknowledge_status(
                pending.status,
                accepted_sequence=acknowledgement.accepted_sequence,
            )
            if acknowledgement.pending_cancel is not None:
                cancel = acknowledgement.pending_cancel
                self._receipts.record_cancel(cancel)
                if cancellation_token is not None:
                    cancellation_token.request(cancel.reason)
                self._acknowledge_cancel(cancel.cancel_id)

    def _drain_pending_cancellations(self) -> None:
        for cancel in self._receipts.pending_cancellations():
            self._acknowledge_cancel(cancel.cancel_id)

    def _acknowledge_cancel(self, cancel_id: str) -> None:
        acknowledged = self._client.acknowledge_cancel(cancel_id)
        if acknowledged.cancel_id != cancel_id:
            raise RemoteWorkerRepositoryConflictError(
                "remote cancellation acknowledgement identity is invalid"
            )
        self._receipts.acknowledge_cancel(cancel_id)

    def _recover_one(self) -> _typing.Tuple[_typing.Union[RemoteWorkerAttemptReceipt, None], bool]:
        recovered = False
        for receipt in self._receipts.unreconciled_attempts():
            authoritative = self._client.get_attempt(
                receipt.task.execution_id,
                receipt.task.attempt,
            )
            if authoritative.task_fingerprint != receipt.task_fingerprint:
                raise RemoteWorkerRepositoryConflictError(
                    "remote attempt reconciliation changed the task fingerprint"
                )
            if authoritative.terminal:
                self._receipts.mark_reconciled(
                    receipt.task.execution_id,
                    receipt.task.attempt,
                )
                recovered = True
                continue
            if authoritative.pending_cancel is not None:
                self._receipts.record_cancel(authoritative.pending_cancel)
                self._acknowledge_cancel(authoritative.pending_cancel.cancel_id)
            if receipt.terminal:
                raise RemoteWorkerRepositoryConflictError(
                    "dispatcher did not retain an acknowledged terminal Worker status"
                )
            if receipt.latest_status is None:
                if authoritative.pending_cancel is not None:
                    self._stage_terminal_cancel(
                        receipt.task,
                        safe_point="remote_worker_recovered_before_start",
                    )
                    self._drain_pending_statuses()
                    recovered = True
                    continue
                return receipt, recovered

            latest = receipt.latest_status
            if authoritative.pending_cancel is not None:
                if latest.state is not RemoteNodeState.CANCELING:
                    self._stage_status(
                        receipt.task,
                        RemoteNodeState.CANCELING,
                        progress=latest.progress,
                    )
                self._stage_terminal_cancel(
                    receipt.task,
                    safe_point="remote_worker_restart_containment",
                )
            else:
                self._stage_status(
                    receipt.task,
                    RemoteNodeState.FAILED,
                    progress=latest.progress,
                    error=RemoteNodeError(
                        code="REMOTE_WORKER_RESTARTED",
                        message="remote Worker restarted after child-process containment",
                        retryable=True,
                        details={"phase": "restart_reconciliation"},
                    ),
                )
            self._drain_pending_statuses()
            recovered = True
        return None, recovered

    def _execute_receipt(
        self,
        receipt: RemoteWorkerAttemptReceipt,
        *,
        stop_event: _typing.Union[threading.Event, None] = None,
    ) -> None:
        task = receipt.task
        token = CancellationToken()
        self._stage_status(task, RemoteNodeState.RUNNING, progress=0.05)
        self._drain_pending_statuses(token)
        if token.is_requested:
            self._stage_status(task, RemoteNodeState.CANCELING, progress=0.05)
            self._stage_terminal_cancel(
                task,
                safe_point="remote_worker_before_materialization",
            )
            self._drain_pending_statuses(token)
            return

        transport_available = True
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dsnnml-remote") as pool:
            future = pool.submit(self._run_materialized_task, task, token)
            while not future.done():
                try:
                    future.result(timeout=self._heartbeat_interval(task))
                except TimeoutError:
                    if stop_event is not None and stop_event.is_set():
                        token.request(_WORKER_SHUTDOWN_REASON)
                    state = (
                        RemoteNodeState.CANCELING
                        if token.is_requested
                        else RemoteNodeState.RUNNING
                    )
                    if not self._receipts.pending_statuses():
                        self._stage_status(task, state, progress=0.5)
                    if transport_available:
                        try:
                            self._register(available_slots=0)
                            self._drain_pending_statuses(token)
                            self._drain_pending_cancellations()
                        except RemoteTransportError:
                            transport_available = False
                    if token.is_requested:
                        latest = self._receipts.get_attempt(task.execution_id, task.attempt)
                        if (
                            latest is not None
                            and latest.latest_status is not None
                            and latest.latest_status.state is RemoteNodeState.RUNNING
                        ):
                            self._stage_status(
                                task,
                                RemoteNodeState.CANCELING,
                                progress=latest.latest_status.progress,
                            )
                except BaseException:  # noqa: BLE001 - terminal mapper owns failures
                    break

        if stop_event is not None and stop_event.is_set():
            token.request(_WORKER_SHUTDOWN_REASON)
        terminal = self._terminal_status(task, future, token)
        self._receipts.stage_status(terminal)
        if transport_available:
            try:
                self._drain_pending_statuses(token)
            except RemoteTransportError:
                pass

    def _run_materialized_task(
        self,
        task: RemoteNodeTask,
        token: CancellationToken,
    ) -> RemoteNodeResult:
        materialized = None
        failure = None
        try:
            materialized = self._materializer.materialize(task)
            token.raise_if_requested("remote_worker_before_runner")
            registry = self._registry_factory(task.request.envelope.component)
            result = self._process_executor_factory(task).execute(
                registry,
                materialized.request,
                cancellation_token=token,
            )
            token.raise_if_requested("remote_worker_before_output_publish")
            remote_result = self._materializer.publish_result(materialized, result)
            token.raise_if_requested("remote_worker_after_output_publish")
            return remote_result
        except BaseException as exc:  # noqa: BLE001 - cleanup must still run
            failure = exc
            raise
        finally:
            if materialized is not None:
                try:
                    self._materializer.cleanup(materialized)
                except Exception as cleanup_error:
                    if failure is None:
                        raise RemoteMaterializationError(
                            "remote Worker workspace cleanup failed",
                            phase="workspace_cleanup",
                            retryable=False,
                        ) from cleanup_error

    def _terminal_status(
        self,
        task: RemoteNodeTask,
        future: Future[RemoteNodeResult],
        token: CancellationToken,
    ) -> RemoteNodeStatus:
        try:
            result = future.result()
        except CancellationRequested as exc:
            if not self._latest_state_is(task, RemoteNodeState.CANCELING):
                self._stage_status(task, RemoteNodeState.CANCELING, progress=0.5)
            if exc.reason == _WORKER_SHUTDOWN_REASON:
                return self._new_status(
                    task,
                    RemoteNodeState.FAILED,
                    progress=0.5,
                    error=RemoteNodeError(
                        code="REMOTE_WORKER_SHUTDOWN",
                        message="remote Worker stopped and contained its child process",
                        retryable=True,
                        details=self._termination_details(
                            exc,
                            phase="worker_shutdown",
                        ),
                    ),
                )
            return self._new_status(
                task,
                RemoteNodeState.CANCELED,
                progress=0.5,
                cancel_safe_point=exc.safe_point or "remote_worker_runner",
            )
        except RemoteMaterializationError as exc:
            return self._new_status(
                task,
                RemoteNodeState.FAILED,
                progress=0.5,
                error=exc.to_remote_error(),
            )
        except Exception as exc:  # noqa: BLE001 - map process boundary safely
            cause = exc.cause if isinstance(exc, NodeExecutionError) else exc
            if isinstance(cause, NodeWorkerTimeoutError):
                return self._new_status(
                    task,
                    RemoteNodeState.TIMED_OUT,
                    progress=0.5,
                    error=RemoteNodeError(
                        code="REMOTE_TIMEOUT",
                        message="remote node child process exceeded its hard timeout",
                        retryable=False,
                        details=self._termination_details(cause, phase="runner"),
                    ),
                )
            return self._new_status(
                task,
                RemoteNodeState.FAILED,
                progress=0.5,
                error=RemoteNodeError(
                    code="REMOTE_EXECUTION_FAILED",
                    message="remote node Runner execution failed",
                    retryable=False,
                    details={
                        "phase": "runner",
                        "exception_type": type(cause).__name__,
                    },
                ),
            )
        if token.is_requested:
            if not self._latest_state_is(task, RemoteNodeState.CANCELING):
                self._stage_status(task, RemoteNodeState.CANCELING, progress=0.5)
            return self._new_status(
                task,
                RemoteNodeState.CANCELED,
                progress=0.5,
                cancel_safe_point="remote_worker_after_runner",
            )
        return self._new_status(
            task,
            RemoteNodeState.SUCCEEDED,
            progress=1.0,
            result=result,
        )

    @staticmethod
    def _termination_details(error: BaseException, *, phase: str) -> dict:
        details = {"phase": phase}
        termination = getattr(error, "process_termination", None)
        if isinstance(termination, dict):
            details["process_termination"] = termination
        return details

    def _stage_terminal_cancel(self, task: RemoteNodeTask, *, safe_point: str) -> None:
        self._receipts.stage_status(
            self._new_status(
                task,
                RemoteNodeState.CANCELED,
                progress=0.0,
                cancel_safe_point=safe_point,
            )
        )

    def _stage_status(
        self,
        task: RemoteNodeTask,
        state: RemoteNodeState,
        *,
        progress: float,
        error: _typing.Union[RemoteNodeError, None] = None,
    ) -> RemoteNodeStatus:
        status = self._new_status(
            task,
            state,
            progress=progress,
            error=error,
        )
        self._receipts.stage_status(status)
        return status

    def _new_status(
        self,
        task: RemoteNodeTask,
        state: RemoteNodeState,
        *,
        progress: float,
        result: _typing.Union[RemoteNodeResult, None] = None,
        error: _typing.Union[RemoteNodeError, None] = None,
        cancel_safe_point: str = "",
    ) -> RemoteNodeStatus:
        receipt = self._receipts.get_attempt(task.execution_id, task.attempt)
        if receipt is None:
            raise RemoteWorkerRepositoryConflictError(
                "remote Worker cannot create status before claim receipt"
            )
        now = self._aware_now()
        leased = state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}
        status = RemoteNodeStatus(
            execution_id=task.execution_id,
            idempotency_key=task.idempotency_key,
            attempt=task.attempt,
            sequence=receipt.last_sequence + 1,
            state=state,
            occurred_at=now.isoformat(),
            worker_id=self.worker_id,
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
        status.validate()
        return status

    def _latest_state_is(self, task: RemoteNodeTask, state: RemoteNodeState) -> bool:
        receipt = self._receipts.get_attempt(task.execution_id, task.attempt)
        return (
            receipt is not None
            and receipt.latest_status is not None
            and receipt.latest_status.state is state
        )

    def _heartbeat_interval(self, task: RemoteNodeTask) -> float:
        return float(max(0.1, min(self._heartbeat_seconds, task.lease_seconds / 2)))

    def _aware_now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ValueError("remote Worker clock must return a timezone-aware datetime")
        return value.astimezone(timezone.utc) + self._server_clock_offset

    def _synchronize_clock(self, server_time: str) -> None:
        try:
            parsed = datetime.fromisoformat(server_time.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as exc:
            raise RemoteWorkerRepositoryConflictError(
                "remote control server_time is invalid"
            ) from exc
        if parsed.tzinfo is None:
            raise RemoteWorkerRepositoryConflictError(
                "remote control server_time must include a timezone"
            )
        local = self._clock()
        if not isinstance(local, datetime) or local.tzinfo is None:
            raise ValueError("remote Worker clock must return a timezone-aware datetime")
        self._server_clock_offset = (
            parsed.astimezone(timezone.utc) - local.astimezone(timezone.utc)
        )

    def _default_process_executor(self, task: RemoteNodeTask) -> NodeProcessExecutor:
        return NodeProcessExecutor(
            timeout_seconds=float(task.timeout_seconds),
            cancel_grace_seconds=self._config.cancel_grace_seconds,
            require_parent_death_containment=True,
        )
