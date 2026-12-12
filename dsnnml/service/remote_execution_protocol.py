"""Transport-neutral contracts for future remote graph-node execution.

This module defines the control-plane messages only.  It deliberately does
not provide a queue client, a worker server, credentials, or a registered
``remote`` execution backend.  A future transport adapter must materialize
remote workspace and artifact references before invoking a ``NodeRunner``.
"""

from __future__ import annotations

import json
import re
import typing as _typing
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from urllib.parse import urlparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionRequest

REMOTE_EXECUTION_PROTOCOL_VERSION = "1.0"
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}")
_ERROR_CODE = re.compile(r"[A-Z][A-Z0-9_]{2,127}")


def _require_identifier(name: str, value: str) -> None:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"remote execution {name} is invalid")


def _require_json_object(name: str, value: _typing.Dict[str, Any]) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"remote execution {name} must be an object")
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"remote execution {name} must be JSON serializable") from exc


def _require_aware_timestamp(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"remote execution {name} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"remote execution {name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"remote execution {name} must include a timezone")


def _require_remote_uri(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"remote execution {name} is required")
    if re.match(r"^[A-Za-z]:[\\/]", value):
        raise ValueError(f"remote execution {name} cannot be a local path")
    parsed = urlparse(value)
    if parsed.scheme.lower() in {"", "file"} or not (parsed.netloc or parsed.path):
        raise ValueError(f"remote execution {name} must use a non-file URI")


def _validate_remote_artifact(name: str, artifact: ArtifactRef) -> None:
    if not isinstance(artifact, ArtifactRef):
        raise TypeError(f"remote execution {name} must contain ArtifactRef values")
    artifact.validate()
    _require_remote_uri(f"{name}.uri", artifact.uri)
    if not artifact.checksum:
        raise ValueError(f"remote execution {name}.checksum is required")


class RemoteNodeState(str, Enum):  # noqa: UP042 -- Preserve qualified Python display and plain JSON value.
    def __format__(self, format_spec):
        # Python 3.8 otherwise formats the str mixin value, unlike Python 3.12.
        return format(str(self), format_spec)

    """Worker-visible lifecycle for one logical node attempt."""

    QUEUED = "queued"
    RUNNING = "running"
    CANCELING = "canceling"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELED = "canceled"
    TIMED_OUT = "timed_out"


REMOTE_TERMINAL_STATES = frozenset(
    {
        RemoteNodeState.SUCCEEDED,
        RemoteNodeState.FAILED,
        RemoteNodeState.CANCELED,
        RemoteNodeState.TIMED_OUT,
    }
)

_REMOTE_STATE_TRANSITIONS = {
    RemoteNodeState.QUEUED: frozenset(
        {
            RemoteNodeState.RUNNING,
            RemoteNodeState.CANCELING,
            RemoteNodeState.CANCELED,
            RemoteNodeState.FAILED,
            RemoteNodeState.TIMED_OUT,
        }
    ),
    RemoteNodeState.RUNNING: frozenset(
        {
            RemoteNodeState.CANCELING,
            RemoteNodeState.SUCCEEDED,
            RemoteNodeState.FAILED,
            RemoteNodeState.CANCELED,
            RemoteNodeState.TIMED_OUT,
        }
    ),
    RemoteNodeState.CANCELING: frozenset(
        {
            RemoteNodeState.CANCELED,
            RemoteNodeState.FAILED,
            RemoteNodeState.TIMED_OUT,
        }
    ),
}


def validate_remote_state_transition(
    previous: _typing.Union[RemoteNodeState, str],
    current: _typing.Union[RemoteNodeState, str],
) -> None:
    """Reject lifecycle regressions while accepting duplicate status delivery."""
    try:
        before = RemoteNodeState(previous)
        after = RemoteNodeState(current)
    except (TypeError, ValueError) as exc:
        raise ValueError("remote node state is invalid") from exc
    if before is after:
        return
    if after not in _REMOTE_STATE_TRANSITIONS.get(before, frozenset()):
        raise ValueError(f"invalid remote node state transition: {before.value} -> {after.value}")


@dataclass(frozen=True)
class RemoteResourceRequirements:
    """Provider-neutral minimum resources and worker capabilities."""

    cpu_cores: int = 1
    memory_mb: int = 1024
    accelerator_kind: str = ""
    accelerator_count: int = 0
    capabilities: _typing.Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteResourceRequirements:
        if not isinstance(raw, dict):
            raise TypeError("remote resource requirements must be an object")
        capabilities = raw.get("capabilities") or []
        if not isinstance(capabilities, (list, tuple)):
            raise TypeError("remote resource capabilities must be an array")
        value = cls(
            cpu_cores=raw.get("cpu_cores", 1),
            memory_mb=raw.get("memory_mb", 1024),
            accelerator_kind=str(raw.get("accelerator_kind") or ""),
            accelerator_count=raw.get("accelerator_count", 0),
            capabilities=tuple(capabilities),
        )
        value.validate()
        return value

    def validate(self) -> None:
        if not isinstance(self.cpu_cores, int) or isinstance(self.cpu_cores, bool):
            raise TypeError("remote resource cpu_cores must be an integer")
        if self.cpu_cores < 1:
            raise ValueError("remote resource cpu_cores must be at least 1")
        if not isinstance(self.memory_mb, int) or isinstance(self.memory_mb, bool):
            raise TypeError("remote resource memory_mb must be an integer")
        if self.memory_mb < 1:
            raise ValueError("remote resource memory_mb must be at least 1")
        if not isinstance(self.accelerator_count, int) or isinstance(
            self.accelerator_count, bool
        ):
            raise TypeError("remote resource accelerator_count must be an integer")
        if self.accelerator_count < 0:
            raise ValueError("remote resource accelerator_count cannot be negative")
        if bool(self.accelerator_kind.strip()) != (self.accelerator_count > 0):
            raise ValueError(
                "remote accelerator_kind and accelerator_count must be configured together"
            )
        if not all(
            isinstance(item, str) and _IDENTIFIER.fullmatch(item) is not None
            for item in self.capabilities
        ):
            raise ValueError("remote resource capabilities contain invalid names")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("remote resource capabilities contain duplicates")

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "cpu_cores": self.cpu_cores,
            "memory_mb": self.memory_mb,
            "accelerator_kind": self.accelerator_kind,
            "accelerator_count": self.accelerator_count,
            "capabilities": list(self.capabilities),
        }


@dataclass(frozen=True)
class RemoteNodeTask:
    """One idempotent delivery attempt for a remote node worker.

    ``execution_id`` identifies the logical node execution across attempts.
    ``idempotency_key`` is stable only for duplicate deliveries of the same
    attempt; an explicitly retried attempt receives a new key.
    """

    execution_id: str
    idempotency_key: str
    attempt: int
    request: NodeExecutionRequest
    output_base_uri: str
    created_at: str
    timeout_seconds: int = 3600
    lease_seconds: int = 60
    requirements: RemoteResourceRequirements = field(
        default_factory=RemoteResourceRequirements
    )
    protocol_version: str = REMOTE_EXECUTION_PROTOCOL_VERSION

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteNodeTask:
        if not isinstance(raw, dict):
            raise TypeError("remote node task must be an object")
        value = cls(
            protocol_version=str(raw.get("protocol_version") or ""),
            execution_id=str(raw.get("execution_id") or ""),
            idempotency_key=str(raw.get("idempotency_key") or ""),
            attempt=raw.get("attempt"),
            request=NodeExecutionRequest.from_dict(raw.get("request")),
            output_base_uri=str(raw.get("output_base_uri") or ""),
            created_at=str(raw.get("created_at") or ""),
            timeout_seconds=raw.get("timeout_seconds", 3600),
            lease_seconds=raw.get("lease_seconds", 60),
            requirements=RemoteResourceRequirements.from_dict(
                raw.get("requirements") or {}
            ),
        )
        value.validate()
        return value

    @classmethod
    def from_json(cls, raw: str) -> RemoteNodeTask:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("remote node task must be valid JSON") from exc
        return cls.from_dict(value)

    def validate(self) -> None:
        if self.protocol_version != REMOTE_EXECUTION_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported remote execution protocol: {self.protocol_version}"
            )
        _require_identifier("execution_id", self.execution_id)
        _require_identifier("idempotency_key", self.idempotency_key)
        if not isinstance(self.attempt, int) or isinstance(self.attempt, bool):
            raise TypeError("remote execution attempt must be an integer")
        if self.attempt < 1:
            raise ValueError("remote execution attempt must be at least 1")
        self.request.validate()
        if self.execution_id != self.request.request_id:
            raise ValueError("remote execution_id must equal node request_id")
        _require_aware_timestamp("created_at", self.created_at)
        _require_remote_uri("request.runtime.workspace_uri", self.request.runtime.workspace_uri)
        _require_remote_uri("output_base_uri", self.output_base_uri)
        for port, artifact in self.request.envelope.inputs.items():
            _validate_remote_artifact(f"request.envelope.inputs.{port}", artifact)
        for name, value in {
            "timeout_seconds": self.timeout_seconds,
            "lease_seconds": self.lease_seconds,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"remote execution {name} must be an integer")
            if value < 1:
                raise ValueError(f"remote execution {name} must be at least 1")
        if self.lease_seconds > self.timeout_seconds:
            raise ValueError("remote execution lease_seconds cannot exceed timeout_seconds")
        self.requirements.validate()

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "protocol_version": self.protocol_version,
            "execution_id": self.execution_id,
            "idempotency_key": self.idempotency_key,
            "attempt": self.attempt,
            "request": self.request.to_dict(),
            "output_base_uri": self.output_base_uri,
            "created_at": self.created_at,
            "timeout_seconds": self.timeout_seconds,
            "lease_seconds": self.lease_seconds,
            "requirements": self.requirements.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class RemoteNodeResult:
    """Successful worker result containing durable output references only."""

    request_id: str
    component: str
    node_id: str
    stage_id: str
    output_artifacts: _typing.Dict[str, ArtifactRef]
    metrics: _typing.Dict[str, Any] = field(default_factory=dict)
    outputs: _typing.Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteNodeResult:
        if not isinstance(raw, dict):
            raise TypeError("remote node result must be an object")
        raw_artifacts = raw.get("output_artifacts") or {}
        if not isinstance(raw_artifacts, dict):
            raise TypeError("remote node result output_artifacts must be an object")
        value = cls(
            request_id=str(raw.get("request_id") or ""),
            component=str(raw.get("component") or ""),
            node_id=str(raw.get("node_id") or ""),
            stage_id=str(raw.get("stage_id") or ""),
            output_artifacts={
                str(port): ArtifactRef.from_value(artifact)
                for port, artifact in raw_artifacts.items()
            },
            metrics=dict(raw.get("metrics") or {}),
            outputs=dict(raw.get("outputs") or {}),
        )
        value.validate()
        return value

    def validate(self) -> None:
        for name, value in {
            "request_id": self.request_id,
            "component": self.component,
            "node_id": self.node_id,
            "stage_id": self.stage_id,
        }.items():
            _require_identifier(name, value)
        for port, artifact in self.output_artifacts.items():
            _require_identifier("output port", port)
            _validate_remote_artifact(f"output_artifacts.{port}", artifact)
        _require_json_object("result.metrics", self.metrics)
        _require_json_object("result.outputs", self.outputs)

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "request_id": self.request_id,
            "component": self.component,
            "node_id": self.node_id,
            "stage_id": self.stage_id,
            "output_artifacts": {
                port: artifact.to_dict()
                for port, artifact in sorted(self.output_artifacts.items())
            },
            "metrics": dict(self.metrics),
            "outputs": dict(self.outputs),
        }


@dataclass(frozen=True)
class RemoteNodeError:
    """Stable worker failure shape independent of Python exception classes."""

    code: str
    message: str
    retryable: bool = False
    details: _typing.Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteNodeError:
        if not isinstance(raw, dict):
            raise TypeError("remote node error must be an object")
        value = cls(
            code=str(raw.get("code") or ""),
            message=str(raw.get("message") or ""),
            retryable=raw.get("retryable", False),
            details=dict(raw.get("details") or {}),
        )
        value.validate()
        return value

    def validate(self) -> None:
        if _ERROR_CODE.fullmatch(self.code) is None:
            raise ValueError("remote node error code is invalid")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("remote node error message is required")
        if not isinstance(self.retryable, bool):
            raise TypeError("remote node error retryable must be a boolean")
        _require_json_object("error.details", self.details)

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class RemoteNodeStatus:
    """Sequenced status event emitted by a remote worker or dispatcher."""

    execution_id: str
    idempotency_key: str
    attempt: int
    sequence: int
    state: RemoteNodeState
    occurred_at: str
    worker_id: str = ""
    progress: float = 0.0
    lease_expires_at: str = ""
    result: _typing.Union[RemoteNodeResult, None] = None
    error: _typing.Union[RemoteNodeError, None] = None
    cancel_safe_point: str = ""
    protocol_version: str = REMOTE_EXECUTION_PROTOCOL_VERSION

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteNodeStatus:
        if not isinstance(raw, dict):
            raise TypeError("remote node status must be an object")
        raw_result = raw.get("result")
        raw_error = raw.get("error")
        try:
            state = RemoteNodeState(raw.get("state"))
        except (TypeError, ValueError) as exc:
            raise ValueError("remote node status state is invalid") from exc
        value = cls(
            protocol_version=str(raw.get("protocol_version") or ""),
            execution_id=str(raw.get("execution_id") or ""),
            idempotency_key=str(raw.get("idempotency_key") or ""),
            attempt=raw.get("attempt"),
            sequence=raw.get("sequence"),
            state=state,
            occurred_at=str(raw.get("occurred_at") or ""),
            worker_id=str(raw.get("worker_id") or ""),
            progress=raw.get("progress", 0.0),
            lease_expires_at=str(raw.get("lease_expires_at") or ""),
            result=(RemoteNodeResult.from_dict(raw_result) if raw_result is not None else None),
            error=(RemoteNodeError.from_dict(raw_error) if raw_error is not None else None),
            cancel_safe_point=str(raw.get("cancel_safe_point") or ""),
        )
        value.validate()
        return value

    @classmethod
    def from_json(cls, raw: str) -> RemoteNodeStatus:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("remote node status must be valid JSON") from exc
        return cls.from_dict(value)

    def validate(self) -> None:
        if self.protocol_version != REMOTE_EXECUTION_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported remote execution protocol: {self.protocol_version}"
            )
        _require_identifier("execution_id", self.execution_id)
        _require_identifier("idempotency_key", self.idempotency_key)
        for name, value in {"attempt": self.attempt, "sequence": self.sequence}.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"remote node status {name} must be an integer")
            if value < 1:
                raise ValueError(f"remote node status {name} must be at least 1")
        if not isinstance(self.state, RemoteNodeState):
            raise TypeError("remote node status state is invalid")
        _require_aware_timestamp("occurred_at", self.occurred_at)
        if not isinstance(self.progress, (int, float)) or isinstance(self.progress, bool):
            raise TypeError("remote node status progress must be numeric")
        if not 0.0 <= float(self.progress) <= 1.0:
            raise ValueError("remote node status progress must be between 0 and 1")
        if self.state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}:
            _require_identifier("worker_id", self.worker_id)
            _require_aware_timestamp("lease_expires_at", self.lease_expires_at)
        elif self.lease_expires_at:
            _require_aware_timestamp("lease_expires_at", self.lease_expires_at)
        if self.state is RemoteNodeState.SUCCEEDED:
            if self.result is None or self.error is not None:
                raise ValueError("succeeded remote node status requires only a result")
            self.result.validate()
        elif self.result is not None:
            raise ValueError("non-succeeded remote node status cannot contain a result")
        if self.state in {RemoteNodeState.FAILED, RemoteNodeState.TIMED_OUT}:
            if self.error is None:
                raise ValueError("failed remote node status requires an error")
            self.error.validate()
        elif self.error is not None:
            raise ValueError("only failed or timed_out remote node status can contain an error")
        if self.state is RemoteNodeState.CANCELED and not self.cancel_safe_point.strip():
            raise ValueError("canceled remote node status requires cancel_safe_point")

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        value = {
            "protocol_version": self.protocol_version,
            "execution_id": self.execution_id,
            "idempotency_key": self.idempotency_key,
            "attempt": self.attempt,
            "sequence": self.sequence,
            "state": self.state.value,
            "occurred_at": self.occurred_at,
            "worker_id": self.worker_id,
            "progress": float(self.progress),
            "lease_expires_at": self.lease_expires_at,
            "cancel_safe_point": self.cancel_safe_point,
        }
        if self.result is not None:
            value["result"] = self.result.to_dict()
        if self.error is not None:
            value["error"] = self.error.to_dict()
        return value

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class RemoteNodeCancelRequest:
    """Idempotent cancellation command for one logical remote attempt."""

    cancel_id: str
    execution_id: str
    idempotency_key: str
    attempt: int
    reason: str
    requested_at: str
    protocol_version: str = REMOTE_EXECUTION_PROTOCOL_VERSION

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> RemoteNodeCancelRequest:
        if not isinstance(raw, dict):
            raise TypeError("remote node cancel request must be an object")
        value = cls(
            protocol_version=str(raw.get("protocol_version") or ""),
            cancel_id=str(raw.get("cancel_id") or ""),
            execution_id=str(raw.get("execution_id") or ""),
            idempotency_key=str(raw.get("idempotency_key") or ""),
            attempt=raw.get("attempt"),
            reason=str(raw.get("reason") or ""),
            requested_at=str(raw.get("requested_at") or ""),
        )
        value.validate()
        return value

    def validate(self) -> None:
        if self.protocol_version != REMOTE_EXECUTION_PROTOCOL_VERSION:
            raise ValueError(
                f"unsupported remote execution protocol: {self.protocol_version}"
            )
        for name, value in {
            "cancel_id": self.cancel_id,
            "execution_id": self.execution_id,
            "idempotency_key": self.idempotency_key,
        }.items():
            _require_identifier(name, value)
        if not isinstance(self.attempt, int) or isinstance(self.attempt, bool):
            raise TypeError("remote cancel attempt must be an integer")
        if self.attempt < 1:
            raise ValueError("remote cancel attempt must be at least 1")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("remote cancel reason is required")
        _require_aware_timestamp("requested_at", self.requested_at)

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "protocol_version": self.protocol_version,
            "cancel_id": self.cancel_id,
            "execution_id": self.execution_id,
            "idempotency_key": self.idempotency_key,
            "attempt": self.attempt,
            "reason": self.reason,
            "requested_at": self.requested_at,
        }


def validate_remote_status_for_task(
    task: RemoteNodeTask,
    status: RemoteNodeStatus,
) -> None:
    """Bind an independently valid worker event to its authoritative task."""
    task.validate()
    status.validate()
    if status.execution_id != task.execution_id:
        raise ValueError("remote status execution_id does not match task")
    if status.idempotency_key != task.idempotency_key:
        raise ValueError("remote status idempotency_key does not match task")
    if status.attempt != task.attempt:
        raise ValueError("remote status attempt does not match task")
    if status.result is None:
        return
    result = status.result
    expected_identity = {
        "request_id": task.request.request_id,
        "component": task.request.envelope.component,
        "node_id": task.request.envelope.node_id,
        "stage_id": task.request.envelope.stage_id,
    }
    actual_identity = {
        "request_id": result.request_id,
        "component": result.component,
        "node_id": result.node_id,
        "stage_id": result.stage_id,
    }
    if actual_identity != expected_identity:
        raise ValueError("remote result identity does not match task")
    expected_ports = set(task.request.envelope.output_ports)
    actual_ports = set(result.output_artifacts)
    if actual_ports != expected_ports:
        raise ValueError("remote result output ports do not match task")


def validate_remote_status_progression(
    previous: RemoteNodeStatus,
    current: RemoteNodeStatus,
) -> None:
    """Validate ordering and identity between two delivered status events."""
    previous.validate()
    current.validate()
    for name in ("execution_id", "idempotency_key", "attempt"):
        if getattr(previous, name) != getattr(current, name):
            raise ValueError(f"remote status progression changed {name}")
    if current.sequence <= previous.sequence:
        raise ValueError("remote status sequence must increase")
    validate_remote_state_transition(previous.state, current.state)


def validate_remote_cancel_for_task(
    task: RemoteNodeTask,
    cancel: RemoteNodeCancelRequest,
) -> None:
    """Prevent a cancellation command from crossing logical attempts."""
    task.validate()
    cancel.validate()
    for name in ("execution_id", "idempotency_key", "attempt"):
        if getattr(task, name) != getattr(cancel, name):
            raise ValueError(f"remote cancel {name} does not match task")
