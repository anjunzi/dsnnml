"""Fail-closed R4.4 production gate over deployment and drill evidence."""

from __future__ import annotations

import json
import re
import typing as _typing
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.service.remote_evidence_record import (
    TARGET_EVIDENCE_KINDS,
    file_sha256,
    resolve_bundle_file,
    validate_target_evidence_record,
)

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_PREFLIGHT_CHECKS = frozenset(
    {
        "host_os",
        "python_3_8",
        "local_data_directories",
        "docker_server",
        "docker_compose_v2",
        "integration_network",
        "compose_render",
        "immutable_images",
        "container_security",
        "remote_opt_in",
        "isolation_labels",
    }
)
_LOCAL_CASES = frozenset(
    {
        "D1_network_partition_fails_closed",
        "D2_verified_isolation_recovery",
        "D3_stale_evidence_fails_closed",
        "D4_control_plane_restart",
    }
)
_TARGET_EVIDENCE = TARGET_EVIDENCE_KINDS


def build_remote_production_gate(
    preflight_path: Path,
    fault_gate_path: Path,
    evidence_manifest_path: Path,
    *,
    generated_at: _typing.Union[datetime, None] = None,
) -> _typing.Dict[str, Any]:
    """Validate all R4.4 evidence and produce one immutable gate decision."""
    preflight = _load_object(preflight_path, "deployment preflight report")
    fault_gate = _load_object(fault_gate_path, "D1-D4 fault gate report")
    manifest = _load_object(evidence_manifest_path, "target evidence manifest")
    preflight_hash = _file_sha256(preflight_path)
    fault_gate_hash = _file_sha256(fault_gate_path)
    _validate_preflight(preflight)
    _validate_fault_gate(fault_gate)
    scenarios = _validate_manifest(
        manifest,
        evidence_manifest_path.parent,
        preflight_hash=preflight_hash,
        fault_gate_hash=fault_gate_hash,
    )

    checks = [
        _check("ubuntu_docker_preflight", bool(preflight["passed"])),
        _check("local_D1_D4", bool(fault_gate["passed"])),
    ]
    checks.extend(_check(name, bool(scenarios[name]["passed"])) for name in _TARGET_EVIDENCE)
    blockers = [row["check_id"] for row in checks if not row["passed"]]
    selected = generated_at or datetime.now(timezone.utc)
    if selected.tzinfo is None:
        raise ValueError("production gate generated_at must be timezone-aware")
    return {
        "schema_version": "1.0",
        "generated_at": _timestamp(selected),
        "passed": not blockers,
        "remote_executor_registered": False,
        "scope": "r4_4_production_readiness_gate",
        "environment": manifest["environment"],
        "code_version": manifest["code_version"],
        "operator": manifest["operator"],
        "reviewer": manifest["reviewer"],
        "source_reports": {
            "deployment_preflight_sha256": preflight_hash,
            "local_fault_gate_sha256": fault_gate_hash,
            "target_evidence_manifest_sha256": _file_sha256(evidence_manifest_path),
        },
        "checks": checks,
        "blockers": blockers,
    }


def _validate_preflight(report: _typing.Mapping[str, Any]) -> None:
    _require_exact_keys(
        report,
        {
            "schema_version",
            "observed_at",
            "passed",
            "remote_executor_registered",
            "scope",
            "host",
            "checks",
            "target_environment_pending",
        },
        "deployment preflight report",
    )
    if report.get("schema_version") != "3.0":
        raise ValueError("deployment preflight report requires schema_version 3.0")
    if report.get("scope") != "ubuntu_docker_read_only_preflight":
        raise ValueError("deployment preflight report scope is invalid")
    if report.get("remote_executor_registered") is not False:
        raise ValueError("deployment preflight must keep remote executor unregistered")
    host = report.get("host")
    if not isinstance(host, Mapping) or host.get("system") != "Linux" or host.get("os_id") != "ubuntu":
        raise ValueError("deployment preflight report is not from Ubuntu Linux")
    _require_exact_keys(
        host,
        {
            "system",
            "os_id",
            "os_version_id",
            "python_version",
            "kernel_release",
            "environment_kind",
        },
        "deployment preflight host",
    )
    if host.get("environment_kind") != "native_linux":
        raise ValueError("deployment preflight report is not from native Linux")
    if not str(host.get("python_version", "")).startswith("3.8."):
        raise ValueError("deployment preflight report is not from Python 3.8")
    _validate_named_results(report.get("checks"), _PREFLIGHT_CHECKS, "check_id", "preflight")
    for row in report["checks"]:
        _require_exact_keys(row, {"check_id", "passed", "detail"}, "preflight check")
    if report.get("passed") is not all(row["passed"] for row in report["checks"]):
        raise ValueError("deployment preflight passed flag is inconsistent")


def _validate_fault_gate(report: _typing.Mapping[str, Any]) -> None:
    _require_exact_keys(
        report,
        {
            "schema_version",
            "started_at",
            "passed",
            "remote_executor_registered",
            "scope",
            "cases",
            "target_environment_pending",
        },
        "D1-D4 fault gate report",
    )
    if report.get("schema_version") != "1.0" or report.get("scope") != "local_deterministic_D1_D4":
        raise ValueError("D1-D4 fault gate report identity is invalid")
    if report.get("remote_executor_registered") is not False:
        raise ValueError("D1-D4 gate must keep remote executor unregistered")
    _validate_named_results(report.get("cases"), _LOCAL_CASES, "name", "D1-D4")
    for row in report["cases"]:
        _require_exact_keys(row, {"name", "passed", "observed"}, "D1-D4 case")
    if report.get("passed") is not all(row["passed"] for row in report["cases"]):
        raise ValueError("D1-D4 fault gate passed flag is inconsistent")


def _validate_manifest(
    manifest: _typing.Mapping[str, Any],
    bundle_dir: Path,
    *,
    preflight_hash: str,
    fault_gate_hash: str,
) -> _typing.Dict[str, _typing.Mapping[str, Any]]:
    _require_exact_keys(
        manifest,
        {
            "schema_version",
            "environment",
            "code_version",
            "remote_executor_registered",
            "preflight_report_sha256",
            "fault_gate_report_sha256",
            "operator",
            "reviewer",
            "scenarios",
        },
        "target evidence manifest",
    )
    if manifest["schema_version"] != "1.1" or manifest["remote_executor_registered"] is not False:
        raise ValueError("target evidence manifest identity is invalid")
    for name in ("environment", "code_version", "operator", "reviewer"):
        if (
            not isinstance(manifest[name], str)
            or not manifest[name].strip()
            or len(manifest[name]) > 128
        ):
            raise ValueError(
                f"target evidence manifest {name} must be non-empty and at most 128 characters"
            )
    if manifest["operator"].strip() == manifest["reviewer"].strip():
        raise ValueError("target evidence operator and reviewer must be different")
    if manifest["preflight_report_sha256"] != preflight_hash:
        raise ValueError("target evidence does not bind the supplied preflight report")
    if manifest["fault_gate_report_sha256"] != fault_gate_hash:
        raise ValueError("target evidence does not bind the supplied D1-D4 report")

    rows = manifest["scenarios"]
    _validate_named_results(rows, frozenset(_TARGET_EVIDENCE), "scenario_id", "target")
    scenarios = {row["scenario_id"]: row for row in rows}
    for scenario_id, required_kinds in _TARGET_EVIDENCE.items():
        row = scenarios[scenario_id]
        _require_exact_keys(
            row,
            {"scenario_id", "started_at", "completed_at", "passed", "evidence"},
            scenario_id,
        )
        started = _parse_timestamp(row["started_at"], f"{scenario_id}.started_at")
        completed = _parse_timestamp(row["completed_at"], f"{scenario_id}.completed_at")
        if completed < started:
            raise ValueError(f"{scenario_id} completed_at precedes started_at")
        evidence = row["evidence"]
        if not isinstance(evidence, list):
            raise ValueError(f"{scenario_id} evidence must be an array")
        kinds = [item.get("kind") if isinstance(item, Mapping) else None for item in evidence]
        if len(kinds) != len(set(kinds)) or set(kinds) != required_kinds:
            raise ValueError(f"{scenario_id} evidence kinds are incomplete or duplicated")
        evidence_passed = []
        for item in evidence:
            record = _validate_evidence_file(
                item,
                bundle_dir,
                scenario_id,
                environment=manifest["environment"],
                code_version=manifest["code_version"],
            )
            observed = _parse_timestamp(
                record["observed_at"], f"{scenario_id}.{item['kind']}.observed_at"
            )
            if observed < started or observed > completed:
                raise ValueError(f"{scenario_id} evidence falls outside scenario time window")
            evidence_passed.append(record["passed"])
        if row["passed"] is not all(evidence_passed):
            raise ValueError(f"{scenario_id} passed flag is inconsistent with evidence records")
    return scenarios


def _validate_evidence_file(
    item: _typing.Mapping[str, Any],
    bundle_dir: Path,
    scenario_id: str,
    *,
    environment: str,
    code_version: str,
) -> _typing.Mapping[str, Any]:
    _require_exact_keys(item, {"kind", "path", "sha256"}, f"{scenario_id} evidence")
    expected = item["sha256"]
    if not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ValueError(f"{scenario_id} evidence sha256 is invalid")
    resolved = resolve_bundle_file(bundle_dir, item["path"], f"{scenario_id} evidence")
    if _file_sha256(resolved) != expected:
        raise ValueError(f"{scenario_id} evidence sha256 mismatch: {item['path']}")
    record = _load_object(resolved, f"{scenario_id} evidence record")
    validate_target_evidence_record(
        record,
        bundle_dir=bundle_dir,
        expected_environment=environment,
        expected_code_version=code_version,
        expected_scenario_id=scenario_id,
        expected_kind=item["kind"],
    )
    return record


def _validate_named_results(rows: Any, expected: _typing.FrozenSet[str], key: str, label: str) -> None:
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError(f"{label} results must be an array of objects")
    names = [row.get(key) for row in rows]
    if len(names) != len(set(names)) or set(names) != expected:
        raise ValueError(f"{label} results are incomplete or duplicated")
    if any(not isinstance(row.get("passed"), bool) for row in rows):
        raise ValueError(f"{label} passed values must be boolean")


def _load_object(path: Path, label: str) -> _typing.Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _require_exact_keys(value: _typing.Mapping[str, Any], expected: _typing.Set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} contains unknown or missing fields")


def _parse_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an RFC 3339 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{label} must be an RFC 3339 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed


def _file_sha256(path: Path) -> str:
    return file_sha256(path)


def _check(check_id: str, passed: bool) -> _typing.Dict[str, Any]:
    return {"check_id": check_id, "passed": passed}


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
