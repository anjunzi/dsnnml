"""Strict, self-contained target-environment evidence records for R4.4."""

from __future__ import annotations

import hashlib
import json
import math
import typing as _typing
from datetime import datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping, Sequence

TARGET_EVIDENCE_KINDS = {
    "target_docker_isolation": frozenset(
        {
            "query_before",
            "isolation_apply",
            "container_inspect_after",
            "reconciliation_report",
        }
    ),
    "D5_certificate_rotation_and_revocation": frozenset(
        {
            "control_check_before",
            "control_check_after",
            "new_certificate_connection",
            "revoked_certificate_rejection",
            "crl_snapshot",
            "alert_state",
        }
    ),
    "D6_alert_delivery_and_recovery": frozenset(
        {"alert_trigger", "notification_delivery", "alert_recovery"}
    ),
}

_RECORD_KEYS = {
    "schema_version",
    "environment",
    "code_version",
    "scenario_id",
    "kind",
    "observed_at",
    "passed",
    "remote_executor_registered",
    "producer",
    "summary",
    "observations",
    "attachments",
}
_PRODUCER_KEYS = {"tool", "version", "command"}
_ATTACHMENT_KEYS = {"path", "sha256"}


def build_target_evidence_record(
    *,
    bundle_dir: Path,
    environment: str,
    code_version: str,
    scenario_id: str,
    kind: str,
    observed_at: str,
    passed: bool,
    producer: Mapping[str, str],
    summary: str,
    observations: Mapping[str, Any],
    attachment_paths: Sequence[Path] = (),
) -> _typing.Dict[str, Any]:
    """Build and validate one immutable record without changing target state."""
    base = bundle_dir.resolve()
    attachments = []
    for path in attachment_paths:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(base)
        except ValueError as exc:
            raise ValueError("evidence attachment must stay inside the bundle") from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"evidence attachment is not a file: {path}")
        attachments.append(
            {
                "path": relative.as_posix(),
                "sha256": file_sha256(resolved),
            }
        )
    record = {
        "schema_version": "1.0",
        "environment": environment,
        "code_version": code_version,
        "scenario_id": scenario_id,
        "kind": kind,
        "observed_at": observed_at,
        "passed": passed,
        "remote_executor_registered": False,
        "producer": dict(producer),
        "summary": summary,
        "observations": dict(observations),
        "attachments": attachments,
    }
    validate_target_evidence_record(
        record,
        bundle_dir=base,
        expected_environment=environment,
        expected_code_version=code_version,
        expected_scenario_id=scenario_id,
        expected_kind=kind,
    )
    return record


def validate_target_evidence_record(
    record: Mapping[str, Any],
    *,
    bundle_dir: Path,
    expected_environment: str,
    expected_code_version: str,
    expected_scenario_id: str,
    expected_kind: str,
) -> datetime:
    """Validate record identity, provenance, observations, and attachment hashes."""
    _require_exact_keys(record, _RECORD_KEYS, "target evidence record")
    if record.get("schema_version") != "1.0":
        raise ValueError("target evidence record requires schema_version 1.0")
    if record.get("remote_executor_registered") is not False:
        raise ValueError("target evidence record must keep remote executor unregistered")
    _bounded_text(record.get("environment"), "target evidence record environment", 128)
    _bounded_text(record.get("code_version"), "target evidence record code_version", 128)
    if record.get("environment") != expected_environment:
        raise ValueError("target evidence record environment does not match manifest")
    if record.get("code_version") != expected_code_version:
        raise ValueError("target evidence record code_version does not match manifest")
    if record.get("scenario_id") != expected_scenario_id:
        raise ValueError("target evidence record scenario_id does not match manifest")
    if record.get("kind") != expected_kind:
        raise ValueError("target evidence record kind does not match manifest")
    if expected_kind not in TARGET_EVIDENCE_KINDS.get(expected_scenario_id, frozenset()):
        raise ValueError("target evidence record kind is invalid for scenario")
    if not isinstance(record.get("passed"), bool):
        raise ValueError("target evidence record passed must be boolean")
    _bounded_text(record.get("summary"), "target evidence record summary", 2048)

    producer = record.get("producer")
    if not isinstance(producer, Mapping):
        raise ValueError("target evidence record producer must be an object")
    _require_exact_keys(producer, _PRODUCER_KEYS, "target evidence record producer")
    for name, limit in (("tool", 128), ("version", 128), ("command", 1024)):
        _bounded_text(producer.get(name), f"target evidence record producer.{name}", limit)

    observations = record.get("observations")
    if not isinstance(observations, Mapping) or not 1 <= len(observations) <= 64:
        raise ValueError("target evidence record observations must contain 1 to 64 fields")
    for name, value in observations.items():
        _bounded_text(name, "target evidence observation name", 128)
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValueError("target evidence observation values must be JSON scalars")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("target evidence observation numbers must be finite")
        if isinstance(value, str) and len(value) > 4096:
            raise ValueError("target evidence observation string is too long")

    attachments = record.get("attachments")
    if not isinstance(attachments, list) or len(attachments) > 16:
        raise ValueError("target evidence record attachments must contain at most 16 files")
    paths = []
    for item in attachments:
        if not isinstance(item, Mapping):
            raise ValueError("target evidence attachment must be an object")
        _require_exact_keys(item, _ATTACHMENT_KEYS, "target evidence attachment")
        resolved = resolve_bundle_file(
            bundle_dir, item.get("path"), "target evidence attachment"
        )
        expected = item.get("sha256")
        if not isinstance(expected, str) or expected != file_sha256(resolved):
            raise ValueError("target evidence attachment sha256 mismatch")
        paths.append(str(item["path"]))
    if len(paths) != len(set(paths)):
        raise ValueError("target evidence record attachments must be unique")
    return parse_timestamp(record.get("observed_at"), "target evidence record observed_at")


def resolve_bundle_file(bundle_dir: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} path must be non-empty")
    normalized = relative.replace("\\", "/")
    if PurePosixPath(normalized).is_absolute() or PureWindowsPath(relative).is_absolute():
        raise ValueError(f"{label} path must be relative")
    if ".." in PurePosixPath(normalized).parts:
        raise ValueError(f"{label} path cannot escape the bundle")
    base = bundle_dir.resolve()
    resolved = (base / normalized).resolve()
    try:
        resolved.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"{label} path escapes the bundle") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file is missing: {relative}")
    return resolved


def load_json_object(path: Path, label: str) -> _typing.Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def parse_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an RFC 3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an RFC 3339 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _bounded_text(value: Any, label: str, limit: int) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{label} must be non-empty and at most {limit} characters")


def _require_exact_keys(value: Mapping[str, Any], expected: _typing.Set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} contains unknown or missing fields")
