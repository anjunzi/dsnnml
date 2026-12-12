from __future__ import annotations

import json
import re
import typing as _typing
from pathlib import Path

import pytest

from dsnnml.service.remote_evidence_record import (
    TARGET_EVIDENCE_KINDS,
    build_target_evidence_record,
)
from dsnnml.service.remote_evidence_record_cli import main


def _arguments(tmp_path: Path, output: Path) -> _typing.List[str]:
    observations = tmp_path / "observations.json"
    observations.write_text(
        json.dumps({"expected": "accepted", "observed": "accepted"}),
        encoding="utf-8",
    )
    attachment = tmp_path / "openssl-output.txt"
    attachment.write_text("verified", encoding="utf-8")
    return [
        "--environment",
        "ubuntu-prod-drill-01",
        "--code-version",
        "git:0123456789abcdef",
        "--scenario-id",
        "D5_certificate_rotation_and_revocation",
        "--kind",
        "new_certificate_connection",
        "--observed-at",
        "2026-08-10T00:02:30Z",
        "--passed",
        "--producer-tool",
        "openssl",
        "--producer-version",
        "3.0.2",
        "--producer-command",
        "openssl s_client <redacted>",
        "--summary",
        "new certificate accepted",
        "--observations",
        str(observations),
        "--attachment",
        str(attachment),
        "--output",
        str(output),
    ]


def test_cli_creates_hashed_immutable_record(tmp_path: Path):
    output = tmp_path / "record.json"

    assert main(_arguments(tmp_path, output)) == 0

    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["passed"] is True
    assert record["remote_executor_registered"] is False
    assert record["attachments"][0]["path"] == "openssl-output.txt"
    assert record["attachments"][0]["sha256"].startswith("sha256:")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        main(_arguments(tmp_path, output))


def test_target_runbook_enumerates_the_exact_thirteen_required_records():
    runbook = (
        Path(__file__).resolve().parents[2]
        / "design"
        / "R4.4远程执行生产故障演练手册.md"
    ).read_text(encoding="utf-8")
    rows = re.findall(
        r"^\|\s*\d{2}\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|",
        runbook,
        flags=re.MULTILINE,
    )
    expected = {
        (scenario_id, kind)
        for scenario_id, kinds in TARGET_EVIDENCE_KINDS.items()
        for kind in kinds
    }

    assert len(rows) == 13
    assert set(rows) == expected


def test_builder_rejects_attachment_outside_bundle(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not in bundle", encoding="utf-8")

    with pytest.raises(ValueError, match="inside the bundle"):
        build_target_evidence_record(
            bundle_dir=bundle,
            environment="ubuntu-prod-drill-01",
            code_version="git:0123456789abcdef",
            scenario_id="D6_alert_delivery_and_recovery",
            kind="alert_trigger",
            observed_at="2026-08-10T00:02:30Z",
            passed=True,
            producer={"tool": "prometheus", "version": "2", "command": "query"},
            summary="alert fired",
            observations={"state": "firing"},
            attachment_paths=[outside],
        )


def test_builder_rejects_kind_from_another_scenario(tmp_path: Path):
    with pytest.raises(ValueError, match="invalid for scenario"):
        build_target_evidence_record(
            bundle_dir=tmp_path,
            environment="ubuntu-prod-drill-01",
            code_version="git:0123456789abcdef",
            scenario_id="D6_alert_delivery_and_recovery",
            kind="control_check_before",
            observed_at="2026-08-10T00:02:30Z",
            passed=True,
            producer={"tool": "test", "version": "1", "command": "test"},
            summary="wrong kind",
            observations={"state": "firing"},
        )


def test_builder_rejects_nested_observation_values(tmp_path: Path):
    with pytest.raises(ValueError, match="JSON scalars"):
        build_target_evidence_record(
            bundle_dir=tmp_path,
            environment="ubuntu-prod-drill-01",
            code_version="git:0123456789abcdef",
            scenario_id="D6_alert_delivery_and_recovery",
            kind="alert_trigger",
            observed_at="2026-08-10T00:02:30Z",
            passed=True,
            producer={"tool": "test", "version": "1", "command": "test"},
            summary="nested observation",
            observations={"state": {"nested": True}},
        )


def test_builder_rejects_non_finite_observation_numbers(tmp_path: Path):
    with pytest.raises(ValueError, match="must be finite"):
        build_target_evidence_record(
            bundle_dir=tmp_path,
            environment="ubuntu-prod-drill-01",
            code_version="git:0123456789abcdef",
            scenario_id="D6_alert_delivery_and_recovery",
            kind="alert_trigger",
            observed_at="2026-08-10T00:02:30Z",
            passed=True,
            producer={"tool": "test", "version": "1", "command": "test"},
            summary="invalid numeric observation",
            observations={"value": float("nan")},
        )
