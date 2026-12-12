"""Fail-closed Docker isolation for one labelled remote Worker container."""

from __future__ import annotations

import json
import math
import re
import subprocess
import typing as _typing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from dsnnml.service.remote_recovery import WorkerIsolationEvidence

_WORKER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_CONTAINER_ID = re.compile(r"^[0-9a-f]{12,64}$")
_LABEL_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")


@dataclass(frozen=True)
class DockerCommandResult:
    returncode: int
    stdout: str


class DockerCommandRunner(Protocol):
    def run(self, command: Sequence[str], *, timeout_seconds: float) -> DockerCommandResult:
        ...


class SubprocessDockerCommandRunner:
    """Run Docker directly, never through a command shell."""

    def run(self, command: Sequence[str], *, timeout_seconds: float) -> DockerCommandResult:
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Docker isolation command timed out") from exc
        except OSError as exc:
            raise RuntimeError("Docker isolation command could not be executed") from exc
        if len(completed.stdout) > 1024 * 1024:
            raise RuntimeError("Docker isolation command response is too large")
        try:
            stdout = completed.stdout.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RuntimeError("Docker isolation command response is not UTF-8") from exc
        return DockerCommandResult(returncode=completed.returncode, stdout=stdout)


@dataclass(frozen=True)
class DockerIsolationConfig:
    docker_executable: Path
    required_labels: _typing.Tuple[_typing.Tuple[str, str], ...]
    worker_id_label: str
    stop_timeout_seconds: int
    command_timeout_seconds: float

    def validate(self) -> None:
        if not self.docker_executable.is_absolute() or not self.docker_executable.is_file():
            raise ValueError("docker_executable must be an existing absolute file")
        if not self.required_labels or len(self.required_labels) > 16:
            raise ValueError("required_labels must contain 1 to 16 labels")
        keys = set()
        for key, value in self.required_labels:
            _validate_label(key, value)
            if key in keys:
                raise ValueError(f"duplicate required Docker label: {key}")
            keys.add(key)
        if not _LABEL_KEY.fullmatch(self.worker_id_label):
            raise ValueError("worker_id_label is invalid")
        if self.worker_id_label in keys:
            raise ValueError("worker_id_label must not be repeated in required_labels")
        if (
            isinstance(self.stop_timeout_seconds, bool)
            or not isinstance(self.stop_timeout_seconds, int)
            or not 1 <= self.stop_timeout_seconds <= 300
        ):
            raise ValueError("stop_timeout_seconds must be an integer in [1, 300]")
        if (
            isinstance(self.command_timeout_seconds, bool)
            or not isinstance(self.command_timeout_seconds, (int, float))
            or not math.isfinite(self.command_timeout_seconds)
            or not 1 <= self.command_timeout_seconds <= 600
        ):
            raise ValueError("command_timeout_seconds must be numeric in [1, 600]")


@dataclass(frozen=True)
class DockerIsolationResult:
    worker_id: str
    evidence: _typing.Union[WorkerIsolationEvidence, None]
    reason: str

    @property
    def isolated(self) -> bool:
        return self.evidence is not None

    def adapter_response(self) -> _typing.Dict[str, Any]:
        if self.evidence is None:
            return {
                "schema_version": "1.0",
                "worker_id": self.worker_id,
                "isolated": False,
                "reason": self.reason,
            }
        self.evidence.validate()
        return {
            "schema_version": "1.0",
            "worker_id": self.evidence.worker_id,
            "isolated": True,
            "method": self.evidence.method,
            "confirmed_at": self.evidence.confirmed_at,
            "reference": self.evidence.reference,
        }

    def evidence_snapshot(self) -> _typing.Dict[str, Any]:
        if self.evidence is None:
            raise RuntimeError("cannot create evidence before isolation is confirmed")
        self.evidence.validate()
        return {
            "schema_version": "1.0",
            "observations": [
                {
                    "worker_id": self.evidence.worker_id,
                    "method": self.evidence.method,
                    "confirmed_at": self.evidence.confirmed_at,
                    "reference": self.evidence.reference,
                }
            ],
        }


class DockerWorkerIsolation:
    """Query or stop exactly one container selected by protected labels."""

    def __init__(
        self,
        config: DockerIsolationConfig,
        runner: _typing.Union[DockerCommandRunner, None] = None,
    ) -> None:
        config.validate()
        self._config = config
        self._runner = runner or SubprocessDockerCommandRunner()

    def query(self, worker_id: str) -> DockerIsolationResult:
        _validate_worker_id(worker_id)
        container_id = self._find_container(worker_id)
        if container_id is None:
            return DockerIsolationResult(
                worker_id=worker_id,
                evidence=None,
                reason="matching labelled Worker container was not found",
            )
        return self._inspect_result(worker_id, container_id)

    def isolate(self, worker_id: str, *, apply: bool = False) -> DockerIsolationResult:
        _validate_worker_id(worker_id)
        container_id = self._find_container(worker_id)
        if container_id is None:
            return DockerIsolationResult(
                worker_id=worker_id,
                evidence=None,
                reason="matching labelled Worker container was not found",
            )
        current = self._inspect_result(worker_id, container_id)
        if current.isolated or not apply:
            return current
        stopped = self._run(
            "container",
            "stop",
            "--time",
            str(self._config.stop_timeout_seconds),
            container_id,
        )
        after_stop = self._inspect_result(worker_id, container_id)
        if after_stop.isolated:
            return after_stop
        if stopped.returncode != 0 or not after_stop.isolated:
            killed = self._run("container", "kill", container_id)
            if killed.returncode != 0:
                raise RuntimeError("Docker could not stop or kill the Worker container")
        final = self._inspect_result(worker_id, container_id)
        if not final.isolated:
            raise RuntimeError("Worker container is still running after Docker isolation")
        return final

    def _find_container(self, worker_id: str) -> _typing.Union[str, None]:
        command = ["container", "ls", "--all", "--quiet", "--no-trunc"]
        for key, value in self._config.required_labels:
            command.extend(("--filter", f"label={key}={value}"))
        command.extend(("--filter", f"label={self._config.worker_id_label}={worker_id}"))
        result = self._run(*command)
        if result.returncode != 0:
            raise RuntimeError("Docker could not list Worker containers")
        container_ids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if any(not _CONTAINER_ID.fullmatch(item) for item in container_ids):
            raise RuntimeError("Docker returned an invalid container identity")
        if len(container_ids) > 1:
            raise RuntimeError("multiple Docker containers match the Worker identity")
        return container_ids[0] if container_ids else None

    def _inspect_result(self, worker_id: str, container_id: str) -> DockerIsolationResult:
        result = self._run("container", "inspect", container_id)
        if result.returncode != 0:
            raise RuntimeError("Docker could not inspect the Worker container")
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Docker inspect response is not valid JSON") from exc
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise RuntimeError("Docker inspect response must contain one container")
        row = payload[0]
        inspected_id = row.get("Id")
        labels = row.get("Config", {}).get("Labels")
        state = row.get("State")
        if inspected_id != container_id or not isinstance(labels, dict) or not isinstance(state, dict):
            raise RuntimeError("Docker inspect response has invalid identity or state")
        expected = dict(self._config.required_labels)
        expected[self._config.worker_id_label] = worker_id
        if any(labels.get(key) != value for key, value in expected.items()):
            raise RuntimeError("Docker container labels do not match the requested Worker")
        running = state.get("Running")
        if running is True:
            return DockerIsolationResult(
                worker_id=worker_id,
                evidence=None,
                reason="matching Worker container is still running",
            )
        if running is not False:
            raise RuntimeError("Docker container running state is invalid")
        confirmed_at = _docker_timestamp(state.get("FinishedAt"))
        evidence = WorkerIsolationEvidence(
            worker_id=worker_id,
            method="process_exit",
            confirmed_at=confirmed_at,
            reference=f"docker://{container_id}@{confirmed_at}",
        )
        evidence.validate()
        return DockerIsolationResult(worker_id=worker_id, evidence=evidence, reason="")

    def _run(self, *arguments: str) -> DockerCommandResult:
        return self._runner.run(
            (str(self._config.docker_executable), *arguments),
            timeout_seconds=float(self._config.command_timeout_seconds),
        )


def load_docker_isolation_config(path: Path) -> DockerIsolationConfig:
    if not path.is_file():
        raise FileNotFoundError(f"Docker isolation config is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "docker_executable",
        "required_labels",
        "worker_id_label",
        "stop_timeout_seconds",
        "command_timeout_seconds",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Docker isolation config contains unknown or missing fields")
    if payload.get("schema_version") != "1.0":
        raise ValueError("Docker isolation config requires schema_version 1.0")
    labels = payload["required_labels"]
    if not isinstance(labels, Mapping):
        raise ValueError("Docker isolation required_labels must be an object")
    config = DockerIsolationConfig(
        docker_executable=Path(payload["docker_executable"]),
        required_labels=tuple(labels.items()),
        worker_id_label=payload["worker_id_label"],
        stop_timeout_seconds=payload["stop_timeout_seconds"],
        command_timeout_seconds=payload["command_timeout_seconds"],
    )
    config.validate()
    return config


def _validate_worker_id(worker_id: str) -> None:
    if not isinstance(worker_id, str) or not _WORKER_ID.fullmatch(worker_id):
        raise ValueError("Worker identity is invalid")


def _validate_label(key: str, value: str) -> None:
    if not isinstance(key, str) or not _LABEL_KEY.fullmatch(key):
        raise ValueError("required Docker label key is invalid")
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 256
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError("required Docker label value is invalid")


def _docker_timestamp(value: Any) -> str:
    if not isinstance(value, str) or not value or value.startswith("0001-01-01"):
        raise RuntimeError("stopped Docker container has no valid FinishedAt timestamp")
    normalized = value
    match = re.fullmatch(r"(.+\.)(\d+)(Z|[+-]\d\d:\d\d)", value)
    if match:
        normalized = f"{match.group(1)}{match.group(2)[:6].ljust(6, '0')}{match.group(3)}"
    try:
        parsed = datetime.fromisoformat(normalized.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RuntimeError("Docker FinishedAt timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise RuntimeError("Docker FinishedAt timestamp must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
