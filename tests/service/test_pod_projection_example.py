"""Exercise the deliverable script, not a second copy of its example."""

import json
import subprocess
import sys
from pathlib import Path

from dsnnml.service.pod_projection_contracts import projection_contract_catalog


def test_delivered_cli_example_and_refusal_to_overwrite(tmp_path):
    root = tmp_path / "example"
    command = [sys.executable, "-m", "scripts.run_pod_projection_example", "--output-dir", str(root)]
    result = subprocess.run(command, cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=45)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    assert read("contracts.json") == projection_contract_catalog()
    assert read("contracts.json")["production_order_supported"]
    assert read("production_run.json")["status"] == "succeeded"
    assert read("evaluation_report.json")["metrics"]["interval_count"] == 3
    assert read("registration.json")["provenance"]["training_performed"] is False
    before = (root / "projection.zip").read_bytes()
    repeated = subprocess.run(command, cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=15)
    assert repeated.returncode != 0
    assert before == (root / "projection.zip").read_bytes()
