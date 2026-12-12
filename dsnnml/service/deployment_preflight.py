"""Read-only production preflight for the Ubuntu/Docker deployment profile."""

from __future__ import annotations

import json
import platform
import re
import stat
import subprocess
import typing as _typing
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.service.docker_isolation import load_docker_isolation_config

_NETWORK_FILESYSTEMS = frozenset(
    {"9p", "afs", "cifs", "fuse.sshfs", "nfs", "nfs4", "smb2", "smb3", "smbfs"}
)
_DIGEST_IMAGE = re.compile(r"^\S+@sha256:[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


@dataclass(frozen=True)
class DeploymentPreflightConfig:
    docker_executable: Path
    findmnt_executable: Path
    compose_file: Path
    env_file: Path
    isolation_config: Path
    integration_network: str
    runtime_uid: int
    runtime_gid: int
    data_directories: _typing.Tuple[Path, ...]
    command_timeout_seconds: float

    def validate(self) -> None:
        for name, path in (
            ("docker_executable", self.docker_executable),
            ("findmnt_executable", self.findmnt_executable),
            ("compose_file", self.compose_file),
            ("env_file", self.env_file),
            ("isolation_config", self.isolation_config),
        ):
            if not path.is_absolute() or not path.is_file():
                raise ValueError(f"{name} must be an existing absolute file")
        if not _SAFE_NAME.fullmatch(self.integration_network):
            raise ValueError("integration_network is invalid")
        for name, value in (("runtime_uid", self.runtime_uid), ("runtime_gid", self.runtime_gid)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.data_directories or len(self.data_directories) > 16:
            raise ValueError("data_directories must contain 1 to 16 paths")
        if len(set(self.data_directories)) != len(self.data_directories):
            raise ValueError("data_directories must be unique")
        if any(not path.is_absolute() for path in self.data_directories):
            raise ValueError("data_directories must use absolute paths")
        if (
            isinstance(self.command_timeout_seconds, bool)
            or not isinstance(self.command_timeout_seconds, (int, float))
            or not 1 <= self.command_timeout_seconds <= 120
        ):
            raise ValueError("command_timeout_seconds must be numeric in [1, 120]")
        isolation = load_docker_isolation_config(self.isolation_config)
        if isolation.docker_executable != self.docker_executable:
            raise ValueError("preflight and isolation Docker executables must match")


@dataclass(frozen=True)
class DirectoryObservation:
    path: str
    exists: bool
    is_directory: bool
    uid: _typing.Union[int, None]
    gid: _typing.Union[int, None]
    writable: bool
    filesystem_type: str


@dataclass(frozen=True)
class CommandObservation:
    ok: bool
    payload: Any
    reason: str


@dataclass(frozen=True)
class DeploymentHostSnapshot:
    system: str
    os_id: str
    os_version_id: str
    python_version: str
    kernel_release: str
    directories: _typing.Tuple[DirectoryObservation, ...]
    docker_server: CommandObservation
    compose_version: CommandObservation
    compose_config: CommandObservation
    integration_network: CommandObservation


@dataclass(frozen=True)
class PreflightCheck:
    check_id: str
    passed: bool
    detail: str

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {"check_id": self.check_id, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class DeploymentPreflightReport:
    observed_at: str
    checks: _typing.Tuple[PreflightCheck, ...]
    host: _typing.Mapping[str, str]
    scope: str

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> _typing.Dict[str, Any]:
        return {
            "schema_version": "3.0",
            "observed_at": self.observed_at,
            "passed": self.passed,
            "remote_executor_registered": False,
            "scope": self.scope,
            "host": dict(self.host),
            "checks": [check.to_dict() for check in self.checks],
            "target_environment_pending": [
                "D5_certificate_rotation_and_revocation",
                "D6_alert_delivery_and_recovery",
            ],
        }


class DeploymentHostProbe:
    """Capture bounded host facts without changing Docker or filesystem state."""

    def capture(self, config: DeploymentPreflightConfig) -> DeploymentHostSnapshot:
        config.validate()
        os_release = _read_os_release(Path("/etc/os-release"))
        directories = tuple(self._directory(path, config) for path in config.data_directories)
        docker_server = self._json_command(
            config,
            (str(config.docker_executable), "version", "--format", "{{json .Server}}"),
            "Docker server is unavailable",
        )
        compose_version = self._json_command(
            config,
            (str(config.docker_executable), "compose", "version", "--format", "json"),
            "Docker Compose v2 is unavailable",
        )
        compose_config = self._json_command(
            config,
            (
                str(config.docker_executable),
                "compose",
                # Expand the opt-in service definitions for static validation.
                # `compose config` never starts services or enables the profile
                # for a later deployment command.
                "--profile",
                "remote-preview",
                "--env-file",
                str(config.env_file),
                "-f",
                str(config.compose_file),
                "config",
                "--format",
                "json",
            ),
            "Docker Compose configuration could not be rendered",
        )
        integration_network = self._json_command(
            config,
            (
                str(config.docker_executable),
                "network",
                "inspect",
                config.integration_network,
            ),
            "platform integration network is unavailable",
        )
        return DeploymentHostSnapshot(
            system=platform.system(),
            os_id=os_release.get("ID", ""),
            os_version_id=os_release.get("VERSION_ID", ""),
            python_version=platform.python_version(),
            kernel_release=platform.release(),
            directories=directories,
            docker_server=docker_server,
            compose_version=compose_version,
            compose_config=compose_config,
            integration_network=integration_network,
        )

    def _directory(
        self, path: Path, config: DeploymentPreflightConfig
    ) -> DirectoryObservation:
        try:
            stat = path.stat()
        except OSError:
            return DirectoryObservation(str(path), False, False, None, None, False, "")
        filesystem = self._text_command(
            config,
            (str(config.findmnt_executable), "-n", "-o", "FSTYPE", "--target", str(path)),
        )
        return DirectoryObservation(
            path=str(path),
            exists=True,
            is_directory=path.is_dir(),
            uid=getattr(stat, "st_uid", None),
            gid=getattr(stat, "st_gid", None),
            writable=_runtime_identity_can_write(
                stat.st_mode,
                stat.st_uid,
                stat.st_gid,
                config.runtime_uid,
                config.runtime_gid,
            ),
            filesystem_type=filesystem.strip().lower(),
        )

    def _json_command(
        self,
        config: DeploymentPreflightConfig,
        command: _typing.Sequence[str],
        failure_reason: str,
    ) -> CommandObservation:
        result = self._run(command, config.command_timeout_seconds)
        if result.returncode != 0:
            return CommandObservation(False, None, failure_reason)
        try:
            return CommandObservation(True, json.loads(result.stdout), "")
        except json.JSONDecodeError:
            return CommandObservation(False, None, f"{failure_reason}: invalid JSON")

    def _text_command(
        self, config: DeploymentPreflightConfig, command: _typing.Sequence[str]
    ) -> str:
        result = self._run(command, config.command_timeout_seconds)
        return result.stdout if result.returncode == 0 else ""

    @staticmethod
    def _run(command: _typing.Sequence[str], timeout_seconds: float):
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="strict",
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
            return _FailedCommand(str(type(exc).__name__))
        if len(completed.stdout) > 4 * 1024 * 1024:
            return _FailedCommand("response_too_large")
        return completed


@dataclass(frozen=True)
class _FailedCommand:
    reason: str
    returncode: int = -1
    stdout: str = ""


class DeploymentPreflight:
    """Evaluate one captured snapshot through a stable, auditable interface."""

    def evaluate(
        self,
        config: DeploymentPreflightConfig,
        snapshot: DeploymentHostSnapshot,
        *,
        mode: str = "production",
        observed_at: _typing.Union[datetime, None] = None,
    ) -> DeploymentPreflightReport:
        config.validate()
        if mode not in {"production", "wsl-prevalidation"}:
            raise ValueError("preflight mode must be production or wsl-prevalidation")
        environment_kind = _environment_kind(snapshot.kernel_release)
        expected_environment = "native_linux" if mode == "production" else "wsl"
        host_ok = (
            snapshot.system == "Linux"
            and snapshot.os_id == "ubuntu"
            and environment_kind == expected_environment
        )
        checks = [
            _check(
                "host_os",
                host_ok,
                f"{snapshot.system}/{snapshot.os_id or 'unknown'}/{environment_kind}; mode={mode}",
            ),
            _check("python_3_8", snapshot.python_version.startswith("3.8."), snapshot.python_version),
            self._directories(config, snapshot.directories),
            _check(
                "docker_server",
                snapshot.docker_server.ok and isinstance(snapshot.docker_server.payload, Mapping),
                "available" if snapshot.docker_server.ok else snapshot.docker_server.reason,
            ),
            _check(
                "docker_compose_v2",
                snapshot.compose_version.ok and snapshot.compose_version.payload is not None,
                "available" if snapshot.compose_version.ok else snapshot.compose_version.reason,
            ),
            _network_check(config.integration_network, snapshot.integration_network),
        ]
        if snapshot.compose_config.ok and isinstance(snapshot.compose_config.payload, Mapping):
            checks.extend(self._compose_checks(config, snapshot.compose_config.payload))
        else:
            checks.extend(
                (
                    _check("compose_render", False, snapshot.compose_config.reason),
                    _check("immutable_images", False, "compose configuration unavailable"),
                    _check("container_security", False, "compose configuration unavailable"),
                    _check("remote_opt_in", False, "compose configuration unavailable"),
                    _check("isolation_labels", False, "compose configuration unavailable"),
                )
            )
        selected = observed_at or datetime.now(timezone.utc)
        if selected.tzinfo is None:
            raise ValueError("preflight observed_at must be timezone-aware")
        return DeploymentPreflightReport(
            observed_at=selected.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            checks=tuple(checks),
            host={
                "system": snapshot.system,
                "os_id": snapshot.os_id,
                "os_version_id": snapshot.os_version_id,
                "python_version": snapshot.python_version,
                "kernel_release": snapshot.kernel_release,
                "environment_kind": environment_kind,
            },
            scope=(
                "ubuntu_docker_read_only_preflight"
                if mode == "production"
                else "wsl_docker_read_only_prevalidation"
            ),
        )

    @staticmethod
    def _directories(
        config: DeploymentPreflightConfig,
        observations: _typing.Tuple[DirectoryObservation, ...],
    ) -> PreflightCheck:
        by_path = {row.path: row for row in observations}
        failures = []
        for path in config.data_directories:
            row = by_path.get(str(path))
            if row is None or not row.exists or not row.is_directory:
                failures.append(f"{path}:missing")
            elif row.uid != config.runtime_uid or row.gid != config.runtime_gid:
                failures.append(f"{path}:owner")
            elif not row.writable:
                failures.append(f"{path}:not_writable")
            elif not row.filesystem_type or row.filesystem_type in _NETWORK_FILESYSTEMS:
                failures.append(f"{path}:filesystem")
        return _check(
            "local_data_directories",
            not failures,
            "all directories are local and writable" if not failures else ", ".join(failures),
        )

    @staticmethod
    def _compose_checks(
        config: DeploymentPreflightConfig, payload: _typing.Mapping[str, Any]
    ) -> _typing.List[PreflightCheck]:
        services = payload.get("services")
        networks = payload.get("networks")
        if not isinstance(services, Mapping) or not isinstance(networks, Mapping):
            reason = "rendered Compose requires services and networks"
            return [_check(name, False, reason) for name in (
                "compose_render", "immutable_images", "container_security", "remote_opt_in", "isolation_labels"
            )]
        expected_services = {"api", "remote-control", "remote-worker-cpu"}
        compose_ok = expected_services.issubset(services)
        images_ok = compose_ok and all(
            isinstance(row, Mapping) and bool(_DIGEST_IMAGE.fullmatch(str(row.get("image", ""))))
            for row in services.values()
        )
        security_ok = compose_ok and all(_secure_service(row) for row in services.values())
        core = networks.get("core", {})
        remote = networks.get("remote", {})
        api_profiles = services.get("api", {}).get("profiles", [])
        control_profiles = services.get("remote-control", {}).get("profiles", [])
        worker_profiles = services.get("remote-worker-cpu", {}).get("profiles", [])
        remote_ok = (
            not api_profiles
            and control_profiles == ["remote-preview"]
            and worker_profiles == ["remote-preview"]
            and core.get("internal") is True
            and remote.get("internal") is True
        )
        isolation = load_docker_isolation_config(config.isolation_config)
        labels = services.get("remote-worker-cpu", {}).get("labels", {})
        expected_labels = dict(isolation.required_labels)
        label_ok = isinstance(labels, Mapping) and all(
            labels.get(key) == value for key, value in expected_labels.items()
        ) and bool(labels.get(isolation.worker_id_label))
        return [
            _check("compose_render", compose_ok, "required DSNNML services resolved" if compose_ok else "required services missing"),
            _check("immutable_images", images_ok, "all images use sha256 digests" if images_ok else "mutable or invalid image reference"),
            _check("container_security", security_ok, "security and resource limits resolved" if security_ok else "container security constraint missing"),
            _check("remote_opt_in", remote_ok, "remote remains profile-gated" if remote_ok else "remote profile/network boundary invalid"),
            _check("isolation_labels", label_ok, "Worker labels match isolation config" if label_ok else "Worker isolation labels mismatch"),
        ]


def load_deployment_preflight_config(path: Path) -> DeploymentPreflightConfig:
    if not path.is_file():
        raise FileNotFoundError(f"deployment preflight config is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version", "docker_executable", "findmnt_executable", "compose_file",
        "env_file", "isolation_config", "integration_network", "runtime_uid", "runtime_gid",
        "data_directories", "command_timeout_seconds",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("deployment preflight config contains unknown or missing fields")
    if payload.get("schema_version") != "1.0":
        raise ValueError("deployment preflight config requires schema_version 1.0")
    directories = payload["data_directories"]
    if not isinstance(directories, list):
        raise ValueError("deployment preflight data_directories must be an array")
    config = DeploymentPreflightConfig(
        docker_executable=Path(payload["docker_executable"]),
        findmnt_executable=Path(payload["findmnt_executable"]),
        compose_file=Path(payload["compose_file"]),
        env_file=Path(payload["env_file"]),
        isolation_config=Path(payload["isolation_config"]),
        integration_network=payload["integration_network"],
        runtime_uid=payload["runtime_uid"],
        runtime_gid=payload["runtime_gid"],
        data_directories=tuple(Path(item) for item in directories),
        command_timeout_seconds=payload["command_timeout_seconds"],
    )
    config.validate()
    return config


def _read_os_release(path: Path) -> _typing.Dict[str, str]:
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        result[key] = value.strip().strip('"')
    return result


def _environment_kind(kernel_release: str) -> str:
    return "wsl" if "microsoft" in kernel_release.lower() else "native_linux"


def _runtime_identity_can_write(
    mode: int,
    owner_uid: int,
    owner_gid: int,
    runtime_uid: int,
    runtime_gid: int,
) -> bool:
    """Evaluate POSIX write bits as the configured container identity."""
    if runtime_uid == owner_uid:
        return bool(mode & stat.S_IWUSR)
    if runtime_gid == owner_gid:
        return bool(mode & stat.S_IWGRP)
    return bool(mode & stat.S_IWOTH)


def _secure_service(row: Any) -> bool:
    if not isinstance(row, Mapping):
        return False
    volumes = row.get("volumes", [])
    serialized_volumes = json.dumps(volumes, ensure_ascii=True)
    return (
        row.get("read_only") is True
        and "ALL" in row.get("cap_drop", [])
        and "no-new-privileges:true" in row.get("security_opt", [])
        and isinstance(row.get("pids_limit"), int)
        and row.get("pids_limit") > 0
        and row.get("cpus") is not None
        and row.get("mem_limit") is not None
        and "ports" not in row
        and "/var/run/docker.sock" not in serialized_volumes
    )


def _check(check_id: str, passed: bool, detail: str) -> PreflightCheck:
    return PreflightCheck(check_id=check_id, passed=bool(passed), detail=detail[:512])


def _network_check(name: str, observation: CommandObservation) -> PreflightCheck:
    found = (
        observation.ok
        and isinstance(observation.payload, list)
        and any(isinstance(row, Mapping) and row.get("Name") == name for row in observation.payload)
    )
    detail = "available" if found else observation.reason or "integration network identity mismatch"
    return _check("integration_network", found, detail)
