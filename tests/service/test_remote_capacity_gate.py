from __future__ import annotations

import json

import pytest

from dsnnml.service.remote_capacity_cli import main
from dsnnml.service.remote_capacity_gate import (
    RemoteCapacityGateConfig,
    run_remote_capacity_gate,
)


def test_capacity_gate_smoke_exercises_workers_queue_claim_status_and_restart(tmp_path):
    jobs_dir = tmp_path / "capacity"

    report = run_remote_capacity_gate(
        RemoteCapacityGateConfig(
            jobs_dir=jobs_dir,
            worker_count=4,
            concurrent_attempts=2,
            queued_attempts=10,
            operations_per_second=20,
            duration_seconds=0.2,
        )
    )

    assert report["passed"] is True
    assert report["remote_executor_registered"] is False
    assert report["observed"]["workers_registered"] == 4
    assert report["observed"]["active_leases"] == 2
    assert report["observed"]["expired_leases"] == 0
    assert report["observed"]["queued_attempts"] == 8
    assert report["observed"]["duplicate_claims"] == 0
    assert report["observed"]["claim_operations"] >= 2
    assert report["observed"]["status_operations"] >= 2
    assert (
        report["observed"]["minimum_traffic_status_updates_per_active_worker"]
        >= 1
    )
    assert report["observed"]["restart_recovery_seconds"] < 30

    with pytest.raises(FileExistsError, match="refuses an existing ledger"):
        run_remote_capacity_gate(
            RemoteCapacityGateConfig(
                jobs_dir=jobs_dir,
                worker_count=2,
                concurrent_attempts=1,
                queued_attempts=2,
                operations_per_second=1,
                duration_seconds=0.1,
            )
        )


def test_capacity_gate_cli_writes_machine_readable_report(tmp_path, capsys):
    output = tmp_path / "reports" / "capacity.json"

    result = main(
        [
            "--jobs-dir",
            str(tmp_path / "capacity-cli"),
            "--output",
            str(output),
            "--workers",
            "2",
            "--concurrent-attempts",
            "1",
            "--queued-attempts",
            "3",
            "--operations-per-second",
            "10",
            "--duration-seconds",
            "0.1",
        ]
    )

    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert stdout_report == file_report
    assert file_report["passed"] is True
