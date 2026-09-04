from __future__ import annotations

import json
from pathlib import Path

import pytest

from dsnnml.service.remote_fault_cli import main
from dsnnml.service.remote_fault_gate import run_remote_fault_gate

CONTRACT = (
    Path(__file__).parents[2] / "contracts" / "remote-fault-gate-report.schema.json"
)


def test_remote_fault_gate_exercises_d1_through_d4_and_refuses_reuse(tmp_path):
    jobs_dir = tmp_path / "fault-gate"

    report = run_remote_fault_gate(jobs_dir)

    assert report["passed"] is True
    assert report["remote_executor_registered"] is False
    assert report["scope"] == "local_deterministic_D1_D4"
    assert {item["name"] for item in report["cases"]} == {
        "D1_network_partition_fails_closed",
        "D2_verified_isolation_recovery",
        "D3_stale_evidence_fails_closed",
        "D4_control_plane_restart",
    }
    assert all(item["passed"] for item in report["cases"])
    assert report["target_environment_pending"] == [
        "D5_certificate_rotation_and_revocation",
        "D6_alert_delivery_and_recovery",
    ]
    schema = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert set(report) == set(schema["required"])
    allowed_cases = set(schema["properties"]["cases"]["items"]["properties"]["name"]["enum"])
    assert {item["name"] for item in report["cases"]} == allowed_cases

    with pytest.raises(FileExistsError, match="refuses an existing ledger"):
        run_remote_fault_gate(jobs_dir)


def test_remote_fault_gate_cli_writes_report(tmp_path, capsys):
    output = tmp_path / "reports" / "fault-gate.json"

    result = main(
        [
            "--jobs-dir",
            str(tmp_path / "fault-gate-cli"),
            "--output",
            str(output),
        ]
    )

    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert stdout_report == file_report
    assert file_report["passed"] is True
