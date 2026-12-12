"""Fail-closed reconciliation of expired remote Worker leases."""

from __future__ import annotations

import json
import math
import subprocess
import typing as _typing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from dsnnml.service.remote_execution_repository import RemoteExecutionRepository

_ISOLATION_METHODS = frozenset(
    {
        "process_exit",
        "orchestrator_eviction",
        "host_fenced",
        "certificate_revoked",
    }
)


def _utc(value: _typing.Union[datetime, None] = None) -> datetime:
    selected = value or datetime.now(timezone.utc)
    if not isinstance(selected, datetime) or selected.tzinfo is None:
        raise ValueError("remote recovery time must be timezone-aware")
    return selected.astimezone(timezone.utc)


def _parse_timestamp(value: str, *, name: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"remote recovery {name} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"remote recovery {name} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"remote recovery {name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _timestamp(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class WorkerIsolationEvidence:
    """Deployment proof that one old Worker can no longer execute or publish."""

    worker_id: str
    method: str
    confirmed_at: str
    reference: str

    def validate(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id:
            raise ValueError("isolation evidence worker_id is required")
        if self.method not in _ISOLATION_METHODS:
            raise ValueError(f"unsupported isolation method: {self.method}")
        _parse_timestamp(self.confirmed_at, name="confirmed_at")
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("isolation evidence reference is required")
        if len(self.reference) > 512:
            raise ValueError("isolation evidence reference is too long")

    def audit_fields(self) -> _typing.Dict[str, str]:
        self.validate()
        return {
            "isolation_method": self.method,
            "isolation_confirmed_at": self.confirmed_at,
            "isolation_reference": self.reference,
        }


class WorkerIsolationVerifier(Protocol):
    """Resolve deployment-owned isolation evidence for one Worker."""

    def evidence_for(self, worker_id: str) -> _typing.Union[WorkerIsolationEvidence, None]:
        ...


class StaticWorkerIsolationVerifier:
    """Immutable verifier loaded from an operator-produced evidence snapshot."""

    def __init__(self, evidence: Mapping[str, WorkerIsolationEvidence]) -> None:
        self._evidence = dict(evidence)
        for worker_id, item in self._evidence.items():
            item.validate()
            if item.worker_id != worker_id:
                raise ValueError("isolation evidence mapping identity mismatch")

    def evidence_for(self, worker_id: str) -> _typing.Union[WorkerIsolationEvidence, None]:
        return self._evidence.get(worker_id)


class CommandWorkerIsolationVerifier:
    """Query a deployment-owned executable without invoking a command shell."""

    def __init__(self, command: Sequence[str], *, timeout_seconds: float = 10.0) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
        ):
            raise ValueError("isolation adapter timeout_seconds must be finite numeric")
        self._command = tuple(command)
        self._timeout_seconds = float(timeout_seconds)
        _validate_adapter_command(self._command, self._timeout_seconds)

    def evidence_for(self, worker_id: str) -> _typing.Union[WorkerIsolationEvidence, None]:
        if not isinstance(worker_id, str) or not worker_id:
            raise ValueError("isolation adapter worker_id is required")
        command = [part.replace("{worker_id}", worker_id) for part in self._command]
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=self._timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("isolation adapter timed out") from exc
        except OSError as exc:
            raise RuntimeError("isolation adapter could not be executed") from exc
        if completed.returncode != 0:
            raise RuntimeError(
                f"isolation adapter exited with status {completed.returncode}"
            )
        if len(completed.stdout) > 65536:
            raise ValueError("isolation adapter response is too large")
        try:
            payload = json.loads(completed.stdout.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("isolation adapter response must be UTF-8 JSON") from exc
        return _parse_adapter_response(payload, expected_worker_id=worker_id)


@dataclass(frozen=True)
class RemoteRecoveryReport:
    """Auditable dry-run or applied reconciliation result."""

    observed_at: str
    apply: bool
    expired_lease_count: int
    eligible_worker_ids: _typing.Tuple[str, ...]
    blocked_workers: _typing.Tuple[_typing.Dict[str, Any], ...]
    failed_attempts: _typing.Tuple[_typing.Dict[str, Any], ...]

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {
            "schema_version": "1.0",
            "observed_at": self.observed_at,
            "apply": self.apply,
            "expired_lease_count": self.expired_lease_count,
            "eligible_worker_ids": list(self.eligible_worker_ids),
            "blocked_workers": list(self.blocked_workers),
            "failed_attempts": list(self.failed_attempts),
        }


class RemoteLeaseReconciler:
    """Require fresh isolation evidence before terminating expired attempts."""

    def __init__(
        self,
        repository: RemoteExecutionRepository,
        verifier: WorkerIsolationVerifier,
    ) -> None:
        self._repository = repository
        self._verifier = verifier

    def reconcile(
        self,
        *,
        observed_at: _typing.Union[datetime, None] = None,
        apply: bool = False,
    ) -> RemoteRecoveryReport:
        observed = _utc(observed_at)
        expired = self._repository.list_expired_leases(observed_at=observed)
        by_worker: _typing.Dict[str, _typing.List[Any]] = {}
        for record in expired:
            by_worker.setdefault(record.assigned_worker_id, []).append(record)

        eligible = []
        blocked = []
        evidence_fields: _typing.Dict[str, _typing.Dict[str, str]] = {}
        for worker_id, records in sorted(by_worker.items()):
            latest_expiry = max(
                _parse_timestamp(record.lease_expires_at, name="lease_expires_at")
                for record in records
            )
            try:
                evidence = self._verifier.evidence_for(worker_id)
                if evidence is not None:
                    evidence.validate()
            except Exception as exc:
                blocked.append(
                    _blocked(worker_id, records, latest_expiry, "verifier_error", str(exc))
                )
                continue
            if evidence is None:
                blocked.append(
                    _blocked(worker_id, records, latest_expiry, "evidence_missing", "")
                )
                continue
            confirmed_at = _parse_timestamp(evidence.confirmed_at, name="confirmed_at")
            if confirmed_at < latest_expiry:
                blocked.append(
                    _blocked(
                        worker_id,
                        records,
                        latest_expiry,
                        "evidence_stale",
                        evidence.confirmed_at,
                    )
                )
                continue
            eligible.append(worker_id)
            evidence_fields[worker_id] = evidence.audit_fields()

        failed = []
        if apply and eligible:
            completed = self._repository.fail_isolated_expired_leases(
                isolated_worker_ids=eligible,
                isolation_evidence=evidence_fields,
                observed_at=observed,
            )
            failed = [
                {
                    "execution_id": record.task.execution_id,
                    "attempt": record.task.attempt,
                    "worker_id": record.assigned_worker_id,
                    "error_code": record.latest_status.error.code,
                }
                for record in completed
            ]
        return RemoteRecoveryReport(
            observed_at=_timestamp(observed),
            apply=apply,
            expired_lease_count=len(expired),
            eligible_worker_ids=tuple(eligible),
            blocked_workers=tuple(blocked),
            failed_attempts=tuple(failed),
        )


def load_isolation_evidence(path: Path) -> StaticWorkerIsolationVerifier:
    """Load a strict deployment-produced isolation evidence snapshot."""
    if not path.is_file():
        raise FileNotFoundError(f"isolation evidence is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise ValueError("isolation evidence requires schema_version 1.0")
    if set(payload) != {"schema_version", "observations"}:
        raise ValueError("isolation evidence contains unknown or missing fields")
    rows = payload["observations"]
    if not isinstance(rows, list):
        raise ValueError("isolation evidence observations must be an array")
    evidence = {}
    required = {"worker_id", "method", "confirmed_at", "reference"}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError(f"isolation evidence observation {index} has invalid fields")
        item = WorkerIsolationEvidence(
            worker_id=row["worker_id"],
            method=row["method"],
            confirmed_at=row["confirmed_at"],
            reference=row["reference"],
        )
        item.validate()
        if item.worker_id in evidence:
            raise ValueError(f"duplicate isolation evidence Worker: {item.worker_id}")
        evidence[item.worker_id] = item
    return StaticWorkerIsolationVerifier(evidence)


def load_command_isolation_verifier(path: Path) -> CommandWorkerIsolationVerifier:
    """Load a strict deployment adapter command configuration."""
    if not path.is_file():
        raise FileNotFoundError(f"isolation adapter config is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "command", "timeout_seconds"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("isolation adapter config contains unknown or missing fields")
    if payload.get("schema_version") != "1.0":
        raise ValueError("isolation adapter config requires schema_version 1.0")
    command = payload["command"]
    if not isinstance(command, list):
        raise ValueError("isolation adapter command must be an array")
    return CommandWorkerIsolationVerifier(
        command,
        timeout_seconds=payload["timeout_seconds"],
    )


def _validate_adapter_command(command: _typing.Tuple[str, ...], timeout_seconds: float) -> None:
    if not command or len(command) > 32:
        raise ValueError("isolation adapter command requires 1 to 32 arguments")
    if any(
        not isinstance(part, str) or not part or len(part) > 1024 for part in command
    ):
        raise ValueError("isolation adapter command arguments must be non-empty strings")
    if sum(part.count("{worker_id}") for part in command) != 1:
        raise ValueError("isolation adapter command requires one {worker_id} placeholder")
    executable = Path(command[0])
    if not executable.is_absolute() or not executable.is_file():
        raise ValueError("isolation adapter executable must be an existing absolute file")
    if timeout_seconds <= 0 or timeout_seconds > 60:
        raise ValueError("isolation adapter timeout_seconds must be in (0, 60]")


def _parse_adapter_response(
    payload: Any,
    *,
    expected_worker_id: str,
) -> _typing.Union[WorkerIsolationEvidence, None]:
    if not isinstance(payload, dict) or payload.get("schema_version") != "1.0":
        raise ValueError("isolation adapter response requires schema_version 1.0")
    if payload.get("worker_id") != expected_worker_id:
        raise ValueError("isolation adapter response Worker identity mismatch")
    isolated = payload.get("isolated")
    if isolated is False:
        if set(payload) != {"schema_version", "worker_id", "isolated", "reason"}:
            raise ValueError("non-isolated adapter response has invalid fields")
        reason = payload["reason"]
        if not isinstance(reason, str) or not reason or len(reason) > 256:
            raise ValueError("non-isolated adapter reason is invalid")
        return None
    if isolated is not True:
        raise ValueError("isolation adapter response isolated must be boolean")
    if set(payload) != {
        "schema_version",
        "worker_id",
        "isolated",
        "method",
        "confirmed_at",
        "reference",
    }:
        raise ValueError("isolated adapter response has invalid fields")
    evidence = WorkerIsolationEvidence(
        worker_id=payload["worker_id"],
        method=payload["method"],
        confirmed_at=payload["confirmed_at"],
        reference=payload["reference"],
    )
    evidence.validate()
    return evidence


def _blocked(worker_id, records, latest_expiry, reason, detail) -> _typing.Dict[str, Any]:
    return {
        "worker_id": worker_id,
        "attempt_count": len(records),
        "latest_lease_expiry": _timestamp(latest_expiry),
        "reason": reason,
        "detail": detail,
    }
