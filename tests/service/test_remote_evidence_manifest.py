from __future__ import annotations

import json
import typing as _typing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dsnnml.service.remote_evidence_manifest import build_target_evidence_manifest
from dsnnml.service.remote_evidence_manifest_cli import main
from dsnnml.service.remote_evidence_record import TARGET_EVIDENCE_KINDS
from dsnnml.service.remote_production_gate import build_remote_production_gate
from tests.contracts.test_file_contracts import _validate
from tests.service.test_remote_production_gate import LOCAL_CASES, PREFLIGHT_NAMES

CONTRACTS = Path(__file__).parents[2] / "contracts"


def _write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _inputs(tmp_path: Path, *, failed: _typing.Union[_typing.Tuple[str, str], None] = None):
    preflight = _write(
        tmp_path / "preflight.json",
        {
            "schema_version": "3.0",
            "observed_at": "2026-08-10T00:00:00Z",
            "passed": True,
            "remote_executor_registered": False,
            "scope": "ubuntu_docker_read_only_preflight",
            "host": {
                "system": "Linux",
                "os_id": "ubuntu",
                "os_version_id": "24.04",
                "python_version": "3.8.20",
                "kernel_release": "6.8.0-generic",
                "environment_kind": "native_linux",
            },
            "checks": [
                {"check_id": name, "passed": True, "detail": "passed"}
                for name in PREFLIGHT_NAMES
            ],
            "target_environment_pending": [
                "D5_certificate_rotation_and_revocation",
                "D6_alert_delivery_and_recovery",
            ],
        },
    )
    fault_gate = _write(
        tmp_path / "fault-gate.json",
        {
            "schema_version": "1.0",
            "started_at": "2026-08-10T00:00:00Z",
            "passed": True,
            "remote_executor_registered": False,
            "scope": "local_deterministic_D1_D4",
            "cases": [
                {"name": name, "passed": True, "observed": {}} for name in LOCAL_CASES
            ],
            "target_environment_pending": [
                "D5_certificate_rotation_and_revocation",
                "D6_alert_delivery_and_recovery",
            ],
        },
    )
    plan = {
        "schema_version": "1.0",
        "environment": "ubuntu-prod-drill-01",
        "code_version": "git:0123456789abcdef",
        "operator": "deployment-operator",
        "reviewer": "algorithm-reviewer",
        "scenarios": [
            {
                "scenario_id": scenario_id,
                "started_at": "2026-08-10T00:02:00Z",
                "completed_at": "2026-08-10T00:03:00Z",
            }
            for scenario_id in TARGET_EVIDENCE_KINDS
        ],
    }
    plan_path = _write(tmp_path / "plan.json", plan)
    records = []
    for scenario_id, kinds in TARGET_EVIDENCE_KINDS.items():
        for kind in kinds:
            records.append(
                _write(
                    tmp_path / f"{scenario_id}-{kind}.json",
                    {
                        "schema_version": "1.0",
                        "environment": plan["environment"],
                        "code_version": plan["code_version"],
                        "scenario_id": scenario_id,
                        "kind": kind,
                        "observed_at": "2026-08-10T00:02:30Z",
                        "passed": (scenario_id, kind) != failed,
                        "remote_executor_registered": False,
                        "producer": {
                            "tool": "test-producer",
                            "version": "1.0",
                            "command": "test command",
                        },
                        "summary": "reviewed test observation",
                        "observations": {"observed": "expected result"},
                        "attachments": [],
                    },
                )
            )
    return preflight, fault_gate, plan, plan_path, records


def _build(tmp_path: Path, failed: _typing.Union[_typing.Tuple[str, str], None] = None):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path, failed=failed)
    return build_target_evidence_manifest(
        bundle_dir=tmp_path,
        plan=plan,
        preflight_path=preflight,
        fault_gate_path=fault_gate,
        record_paths=records,
    )


def test_complete_records_build_manifest_that_passes_production_gate(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    manifest = build_target_evidence_manifest(
        bundle_dir=tmp_path,
        plan=plan,
        preflight_path=preflight,
        fault_gate_path=fault_gate,
        record_paths=records,
    )
    manifest_path = _write(tmp_path / "target-evidence.json", manifest)

    report = build_remote_production_gate(
        preflight,
        fault_gate,
        manifest_path,
        generated_at=datetime(2026, 8, 10, 1, tzinfo=timezone.utc),
    )

    assert report["passed"] is True
    assert all(row["passed"] for row in manifest["scenarios"])
    _validate(
        json.loads(
            (CONTRACTS / "remote-production-evidence-plan.schema.json").read_text(
                encoding="utf-8"
            )
        ),
        plan,
    )
    _validate(
        json.loads(
            (CONTRACTS / "remote-production-evidence.schema.json").read_text(
                encoding="utf-8"
            )
        ),
        manifest,
    )


def test_failed_record_derives_failed_scenario(tmp_path: Path):
    manifest = _build(tmp_path, failed=("D6_alert_delivery_and_recovery", "alert_trigger"))

    scenarios = {row["scenario_id"]: row for row in manifest["scenarios"]}
    assert scenarios["D6_alert_delivery_and_recovery"]["passed"] is False


def test_missing_and_duplicate_records_are_rejected(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)

    with pytest.raises(ValueError, match="exactly 13"):
        build_target_evidence_manifest(
            bundle_dir=tmp_path,
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records[:-1],
        )
    with pytest.raises(ValueError, match="duplicated"):
        build_target_evidence_manifest(
            bundle_dir=tmp_path,
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records[:-1] + [records[0]],
        )


def test_record_outside_bundle_is_rejected(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)

    with pytest.raises(ValueError, match="inside the bundle"):
        build_target_evidence_manifest(
            bundle_dir=bundle,
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
        )


def test_plan_requires_distinct_operator_and_reviewer(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    plan["reviewer"] = plan["operator"]

    with pytest.raises(ValueError, match="must be different"):
        build_target_evidence_manifest(
            bundle_dir=tmp_path,
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
        )


def test_record_outside_planned_time_window_is_rejected(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    payload = json.loads(records[0].read_text(encoding="utf-8"))
    payload["observed_at"] = "2026-08-10T00:04:00Z"
    _write(records[0], payload)

    with pytest.raises(ValueError, match="outside scenario time window"):
        build_target_evidence_manifest(
            bundle_dir=tmp_path,
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
        )


def test_cli_writes_failed_manifest_and_refuses_overwrite(tmp_path: Path):
    preflight, fault_gate, _, plan_path, records = _inputs(
        tmp_path, failed=("D6_alert_delivery_and_recovery", "alert_trigger")
    )
    output = tmp_path / "manifest.json"
    argv = [
        "--plan",
        str(plan_path),
        "--preflight",
        str(preflight),
        "--fault-gate",
        str(fault_gate),
    ]
    for record in records:
        argv.extend(("--record", str(record)))
    argv.extend(("--output", str(output)))

    assert main(argv) == 2
    assert output.is_file()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main(argv)
