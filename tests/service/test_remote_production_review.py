from __future__ import annotations

import json
import typing as _typing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dsnnml.service.remote_evidence_record import file_sha256
from dsnnml.service.remote_production_review import seal_remote_production_review
from dsnnml.service.remote_production_review_cli import main
from tests.service.test_remote_evidence_manifest import _inputs, _write


def _seal(tmp_path: Path, *, failed: _typing.Union[_typing.Tuple[str, str], None] = None):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path, failed=failed)
    manifest_output = tmp_path / "target-evidence.json"
    gate_output = tmp_path / "production-gate.json"
    manifest, gate = seal_remote_production_review(
        plan=plan,
        preflight_path=preflight,
        fault_gate_path=fault_gate,
        record_paths=records,
        manifest_output=manifest_output,
        gate_output=gate_output,
        generated_at=datetime(2026, 8, 11, 1, tzinfo=timezone.utc),
    )
    return manifest, gate, manifest_output, gate_output


def test_review_prevalidates_and_seals_both_outputs(tmp_path: Path):
    manifest, gate, manifest_output, gate_output = _seal(tmp_path)

    assert manifest_output.is_file()
    assert gate_output.is_file()
    assert gate["passed"] is True
    assert gate["remote_executor_registered"] is False
    assert gate["source_reports"]["target_evidence_manifest_sha256"] == file_sha256(
        manifest_output
    )
    assert json.loads(manifest_output.read_text(encoding="utf-8")) == manifest
    assert json.loads(gate_output.read_text(encoding="utf-8")) == gate
    assert not list(tmp_path.glob(".target-evidence-review-*.json"))


def test_failed_record_seals_a_failed_review(tmp_path: Path):
    manifest, gate, _, _ = _seal(
        tmp_path, failed=("D6_alert_delivery_and_recovery", "alert_trigger")
    )

    scenarios = {row["scenario_id"]: row for row in manifest["scenarios"]}
    assert scenarios["D6_alert_delivery_and_recovery"]["passed"] is False
    assert gate["passed"] is False
    assert gate["blockers"] == ["D6_alert_delivery_and_recovery"]


def test_invalid_production_source_leaves_no_final_outputs(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    payload = json.loads(preflight.read_text(encoding="utf-8"))
    payload["scope"] = "wsl_docker_read_only_prevalidation"
    payload["host"]["environment_kind"] = "wsl"
    payload["host"]["kernel_release"] = "5.15.0-microsoft-standard-WSL2"
    _write(preflight, payload)
    manifest_output = tmp_path / "target-evidence.json"
    gate_output = tmp_path / "production-gate.json"

    with pytest.raises(ValueError, match="scope is invalid"):
        seal_remote_production_review(
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
            manifest_output=manifest_output,
            gate_output=gate_output,
        )

    assert not manifest_output.exists()
    assert not gate_output.exists()
    assert not list(tmp_path.glob(".target-evidence-review-*.json"))


def test_tampered_attachment_leaves_no_sealed_outputs(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    attachment = tmp_path / "observation.txt"
    attachment.write_text("original observation", encoding="utf-8")
    payload = json.loads(records[0].read_text(encoding="utf-8"))
    payload["attachments"] = [{"path": attachment.name, "sha256": file_sha256(attachment)}]
    _write(records[0], payload)
    attachment.write_text("modified observation", encoding="utf-8")
    manifest_output = tmp_path / "target-evidence.json"
    gate_output = tmp_path / "production-gate.json"

    with pytest.raises(ValueError, match="attachment sha256 mismatch"):
        seal_remote_production_review(
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
            manifest_output=manifest_output,
            gate_output=gate_output,
        )

    assert not manifest_output.exists()
    assert not gate_output.exists()
    assert not list(tmp_path.glob(".target-evidence-review-*.json"))


def test_review_requires_one_output_bundle_and_refuses_overwrite(tmp_path: Path):
    preflight, fault_gate, plan, _, records = _inputs(tmp_path)
    other = tmp_path / "other"
    other.mkdir()

    with pytest.raises(ValueError, match="share one bundle"):
        seal_remote_production_review(
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
            manifest_output=tmp_path / "target-evidence.json",
            gate_output=other / "production-gate.json",
        )

    _, _, manifest_output, gate_output = _seal(tmp_path)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        seal_remote_production_review(
            plan=plan,
            preflight_path=preflight,
            fault_gate_path=fault_gate,
            record_paths=records,
            manifest_output=manifest_output,
            gate_output=gate_output,
        )


def test_cli_seals_failed_review_and_returns_two(tmp_path: Path):
    preflight, fault_gate, _, plan_path, records = _inputs(
        tmp_path, failed=("D6_alert_delivery_and_recovery", "alert_trigger")
    )
    manifest_output = tmp_path / "target-evidence.json"
    gate_output = tmp_path / "production-gate.json"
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
    argv.extend(
        (
            "--manifest-output",
            str(manifest_output),
            "--gate-output",
            str(gate_output),
        )
    )

    assert main(argv) == 2
    assert manifest_output.is_file()
    assert json.loads(gate_output.read_text(encoding="utf-8"))["passed"] is False
