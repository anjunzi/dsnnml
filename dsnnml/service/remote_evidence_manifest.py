"""Assemble a strict R4.4 target evidence manifest from immutable records."""

from __future__ import annotations

import typing as _typing
from pathlib import Path
from typing import Any, Mapping, Sequence

from dsnnml.service.remote_evidence_record import (
    TARGET_EVIDENCE_KINDS,
    file_sha256,
    load_json_object,
    parse_timestamp,
    validate_target_evidence_record,
)

_PLAN_KEYS = {"schema_version", "environment", "code_version", "operator", "reviewer", "scenarios"}
_SCENARIO_KEYS = {"scenario_id", "started_at", "completed_at"}


def build_target_evidence_manifest(
    *,
    bundle_dir: Path,
    plan: Mapping[str, Any],
    preflight_path: Path,
    fault_gate_path: Path,
    record_paths: Sequence[Path],
) -> _typing.Dict[str, Any]:
    """Build a manifest while deriving outcomes and every file digest."""
    base = bundle_dir.resolve()
    scenarios = _validate_plan(plan)
    expected_count = sum(len(kinds) for kinds in TARGET_EVIDENCE_KINDS.values())
    if len(record_paths) != expected_count:
        raise ValueError(f"target evidence requires exactly {expected_count} record files")

    records: _typing.Dict[_typing.Tuple[str, str], _typing.Tuple[Path, Mapping[str, Any]]] = {}
    for path in record_paths:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(base)
        except ValueError as exc:
            raise ValueError("target evidence record must stay inside the bundle") from exc
        record = load_json_object(resolved, "target evidence record")
        scenario_id = record.get("scenario_id")
        kind = record.get("kind")
        if not isinstance(scenario_id, str) or kind not in TARGET_EVIDENCE_KINDS.get(
            scenario_id, frozenset()
        ):
            raise ValueError("target evidence record has an invalid scenario_id or kind")
        key = (scenario_id, kind)
        if key in records:
            raise ValueError("target evidence record kinds are duplicated")
        validate_target_evidence_record(
            record,
            bundle_dir=base,
            expected_environment=plan["environment"],
            expected_code_version=plan["code_version"],
            expected_scenario_id=scenario_id,
            expected_kind=kind,
        )
        records[key] = (relative, record)

    expected = {
        (scenario_id, kind)
        for scenario_id, kinds in TARGET_EVIDENCE_KINDS.items()
        for kind in kinds
    }
    if set(records) != expected:
        raise ValueError("target evidence record kinds are incomplete or duplicated")

    manifest_scenarios = []
    for scenario_id, required_kinds in TARGET_EVIDENCE_KINDS.items():
        window = scenarios[scenario_id]
        started = parse_timestamp(window["started_at"], f"{scenario_id}.started_at")
        completed = parse_timestamp(window["completed_at"], f"{scenario_id}.completed_at")
        evidence = []
        passed = True
        for kind in sorted(required_kinds):
            relative, record = records[(scenario_id, kind)]
            observed = parse_timestamp(record["observed_at"], f"{scenario_id}.{kind}.observed_at")
            if observed < started or observed > completed:
                raise ValueError(f"{scenario_id} evidence falls outside scenario time window")
            passed = passed and bool(record["passed"])
            evidence.append(
                {"kind": kind, "path": relative.as_posix(), "sha256": file_sha256(base / relative)}
            )
        manifest_scenarios.append(
            {
                "scenario_id": scenario_id,
                "started_at": window["started_at"],
                "completed_at": window["completed_at"],
                "passed": passed,
                "evidence": evidence,
            }
        )

    return {
        "schema_version": "1.1",
        "environment": plan["environment"],
        "code_version": plan["code_version"],
        "remote_executor_registered": False,
        "preflight_report_sha256": file_sha256(preflight_path),
        "fault_gate_report_sha256": file_sha256(fault_gate_path),
        "operator": plan["operator"],
        "reviewer": plan["reviewer"],
        "scenarios": manifest_scenarios,
    }


def _validate_plan(plan: Mapping[str, Any]) -> _typing.Dict[str, Mapping[str, Any]]:
    _require_exact_keys(plan, _PLAN_KEYS, "target evidence plan")
    if plan.get("schema_version") != "1.0":
        raise ValueError("target evidence plan requires schema_version 1.0")
    for name in ("environment", "code_version", "operator", "reviewer"):
        _bounded_text(plan.get(name), f"target evidence plan {name}")
    if plan["operator"].strip() == plan["reviewer"].strip():
        raise ValueError("target evidence plan operator and reviewer must be different")
    rows = plan.get("scenarios")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("target evidence plan scenarios must be an array of objects")
    scenario_ids = [row.get("scenario_id") for row in rows]
    if len(scenario_ids) != len(set(scenario_ids)) or set(scenario_ids) != set(
        TARGET_EVIDENCE_KINDS
    ):
        raise ValueError("target evidence plan scenarios are incomplete or duplicated")
    scenarios = {row["scenario_id"]: row for row in rows}
    for scenario_id, row in scenarios.items():
        _require_exact_keys(row, _SCENARIO_KEYS, f"target evidence plan {scenario_id}")
        started = parse_timestamp(row["started_at"], f"{scenario_id}.started_at")
        completed = parse_timestamp(row["completed_at"], f"{scenario_id}.completed_at")
        if completed < started:
            raise ValueError(f"{scenario_id} completed_at precedes started_at")
    return scenarios


def _bounded_text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{label} must be non-empty and at most 128 characters")


def _require_exact_keys(value: Mapping[str, Any], expected: _typing.Set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} contains unknown or missing fields")
