from __future__ import annotations

import hashlib
import json
import typing as _typing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dsnnml.service.remote_production_gate import build_remote_production_gate
from dsnnml.service.remote_production_gate_cli import main
from tests.contracts.test_file_contracts import _validate

PREFLIGHT_NAMES = (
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
)
LOCAL_CASES = (
    "D1_network_partition_fails_closed",
    "D2_verified_isolation_recovery",
    "D3_stale_evidence_fails_closed",
    "D4_control_plane_restart",
)
TARGET_KINDS = {
    "target_docker_isolation": (
        "query_before",
        "isolation_apply",
        "container_inspect_after",
        "reconciliation_report",
    ),
    "D5_certificate_rotation_and_revocation": (
        "control_check_before",
        "control_check_after",
        "new_certificate_connection",
        "revoked_certificate_rejection",
        "crl_snapshot",
        "alert_state",
    ),
    "D6_alert_delivery_and_recovery": (
        "alert_trigger",
        "notification_delivery",
        "alert_recovery",
    ),
}
CONTRACTS = Path(__file__).parents[2] / "contracts"


def _sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


def _bundle(tmp_path: Path, *, failed_scenario: _typing.Union[str, None] = None):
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
            "started_at": "2026-08-10T00:01:00Z",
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
    scenarios = []
    for scenario_id, kinds in TARGET_KINDS.items():
        evidence = []
        for index, kind in enumerate(kinds):
            path = tmp_path / f"{scenario_id}-{kind}.json"
            record_passed = scenario_id != failed_scenario or index > 0
            _write(
                path,
                {
                    "schema_version": "1.0",
                    "environment": "ubuntu-prod-drill-01",
                    "code_version": "git:0123456789abcdef",
                    "scenario_id": scenario_id,
                    "kind": kind,
                    "observed_at": "2026-08-10T00:02:30Z",
                    "passed": record_passed,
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
            evidence.append({"kind": kind, "path": path.name, "sha256": _sha(path)})
        scenarios.append(
            {
                "scenario_id": scenario_id,
                "started_at": "2026-08-10T00:02:00Z",
                "completed_at": "2026-08-10T00:03:00Z",
                "passed": scenario_id != failed_scenario,
                "evidence": evidence,
            }
        )
    manifest = _write(
        tmp_path / "target-evidence.json",
        {
            "schema_version": "1.1",
            "environment": "ubuntu-prod-drill-01",
            "code_version": "git:0123456789abcdef",
            "remote_executor_registered": False,
            "preflight_report_sha256": _sha(preflight),
            "fault_gate_report_sha256": _sha(fault_gate),
            "operator": "deployment-operator",
            "reviewer": "algorithm-reviewer",
            "scenarios": scenarios,
        },
    )
    return preflight, fault_gate, manifest


def _build(paths):
    return build_remote_production_gate(
        *paths,
        generated_at=datetime(2026, 8, 10, 1, tzinfo=timezone.utc),
    )


def test_complete_bound_evidence_passes(tmp_path: Path):
    paths = _bundle(tmp_path)
    report = _build(paths)

    assert report["passed"] is True
    assert report["blockers"] == []
    assert report["remote_executor_registered"] is False
    assert [row["check_id"] for row in report["checks"]] == [
        "ubuntu_docker_preflight",
        "local_D1_D4",
        "target_docker_isolation",
        "D5_certificate_rotation_and_revocation",
        "D6_alert_delivery_and_recovery",
    ]
    _validate(
        json.loads(
            (CONTRACTS / "remote-production-evidence.schema.json").read_text(
                encoding="utf-8"
            )
        ),
        json.loads(paths[2].read_text(encoding="utf-8")),
    )
    _validate(
        json.loads(
            (CONTRACTS / "remote-production-gate-report.schema.json").read_text(
                encoding="utf-8"
            )
        ),
        report,
    )
    record_schema = json.loads(
        (CONTRACTS / "remote-production-evidence-record.schema.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    for scenario in manifest["scenarios"]:
        for item in scenario["evidence"]:
            _validate(
                record_schema,
                json.loads((tmp_path / item["path"]).read_text(encoding="utf-8")),
            )


def test_failed_target_scenario_is_a_blocker(tmp_path: Path):
    report = _build(
        _bundle(tmp_path, failed_scenario="D6_alert_delivery_and_recovery")
    )

    assert report["passed"] is False
    assert report["blockers"] == ["D6_alert_delivery_and_recovery"]


def test_tampered_evidence_is_rejected(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    evidence = tmp_path / manifest["scenarios"][0]["evidence"][0]["path"]
    evidence.write_text("tampered", encoding="utf-8")

    with pytest.raises(ValueError, match="sha256 mismatch"):
        _build(paths)


def test_manifest_cannot_reference_outside_bundle(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    manifest["scenarios"][0]["evidence"][0]["path"] = "../outside.json"
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="cannot escape"):
        _build(paths)


def test_manifest_must_bind_supplied_reports(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    manifest["preflight_report_sha256"] = "sha256:" + "0" * 64
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="does not bind"):
        _build(paths)


def test_unstructured_target_evidence_is_rejected(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    item = manifest["scenarios"][0]["evidence"][0]
    evidence = tmp_path / item["path"]
    _write(evidence, {"ok": True})
    item["sha256"] = _sha(evidence)
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="unknown or missing fields"):
        _build(paths)


def test_evidence_environment_must_match_manifest(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    item = manifest["scenarios"][0]["evidence"][0]
    evidence = tmp_path / item["path"]
    record = json.loads(evidence.read_text(encoding="utf-8"))
    record["environment"] = "another-environment"
    _write(evidence, record)
    item["sha256"] = _sha(evidence)
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="environment does not match"):
        _build(paths)


def test_evidence_must_fall_inside_scenario_time_window(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    item = manifest["scenarios"][0]["evidence"][0]
    evidence = tmp_path / item["path"]
    record = json.loads(evidence.read_text(encoding="utf-8"))
    record["observed_at"] = "2026-08-10T00:04:00Z"
    _write(evidence, record)
    item["sha256"] = _sha(evidence)
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="outside scenario time window"):
        _build(paths)


def test_scenario_passed_flag_must_match_records(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    manifest["scenarios"][0]["passed"] = False
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="inconsistent with evidence records"):
        _build(paths)


def test_tampered_record_attachment_is_rejected(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    item = manifest["scenarios"][0]["evidence"][0]
    evidence = tmp_path / item["path"]
    attachment = tmp_path / "docker-inspect.json"
    attachment.write_text("original", encoding="utf-8")
    record = json.loads(evidence.read_text(encoding="utf-8"))
    record["attachments"] = [
        {"path": attachment.name, "sha256": _sha(attachment)}
    ]
    _write(evidence, record)
    item["sha256"] = _sha(evidence)
    _write(paths[2], manifest)
    attachment.write_text("tampered", encoding="utf-8")

    with pytest.raises(ValueError, match="attachment sha256 mismatch"):
        _build(paths)


def test_source_report_unknown_field_is_rejected(tmp_path: Path):
    paths = _bundle(tmp_path)
    preflight = json.loads(paths[0].read_text(encoding="utf-8"))
    preflight["unexpected"] = True
    _write(paths[0], preflight)

    with pytest.raises(ValueError, match="unknown or missing"):
        _build(paths)


@pytest.mark.parametrize("field,value,expected", [
    ("schema_version", "1.1", "requires schema_version 3.0"),
    ("python_version", "3.12.16", "not from Python 3.8"),
    ("python_version", "3.11.10", "not from Python 3.8"),
    ("python_version", "3.13.0", "not from Python 3.8"),
])
def test_foreign_runtime_preflight_is_rejected(tmp_path: Path, field, value, expected):
    paths = _bundle(tmp_path)
    preflight = json.loads(paths[0].read_text(encoding="utf-8"))
    target = preflight if field == "schema_version" else preflight["host"]
    target[field] = value
    _write(paths[0], preflight)
    # Rebind the synthetic manifest: rejection must be semantic, not a stale hash.
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    manifest["preflight_report_sha256"] = _sha(paths[0])
    _write(paths[2], manifest)
    with pytest.raises(ValueError, match=expected):
        _build(paths)


def test_wsl_prevalidation_cannot_satisfy_production_gate(tmp_path: Path):
    paths = _bundle(tmp_path)
    preflight = json.loads(paths[0].read_text(encoding="utf-8"))
    preflight["scope"] = "wsl_docker_read_only_prevalidation"
    preflight["host"]["kernel_release"] = "5.15.0-microsoft-standard-WSL2"
    preflight["host"]["environment_kind"] = "wsl"
    _write(paths[0], preflight)

    with pytest.raises(ValueError, match="scope is invalid"):
        _build(paths)


def test_operator_and_reviewer_must_be_different(tmp_path: Path):
    paths = _bundle(tmp_path)
    manifest = json.loads(paths[2].read_text(encoding="utf-8"))
    manifest["reviewer"] = manifest["operator"]
    _write(paths[2], manifest)

    with pytest.raises(ValueError, match="must be different"):
        _build(paths)


def test_cli_refuses_to_overwrite_report(tmp_path: Path):
    paths = _bundle(tmp_path)
    output = tmp_path / "gate.json"

    assert main(
        [
            "--preflight",
            str(paths[0]),
            "--fault-gate",
            str(paths[1]),
            "--target-evidence",
            str(paths[2]),
            "--output",
            str(output),
        ]
    ) == 0
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main(
            [
                "--preflight",
                str(paths[0]),
                "--fault-gate",
                str(paths[1]),
                "--target-evidence",
                str(paths[2]),
                "--output",
                str(output),
            ]
        )
