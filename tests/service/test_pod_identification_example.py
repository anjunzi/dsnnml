"""Execute the actual delivered CLI, including real tiny CPU identification."""

import json
import subprocess
import sys
from pathlib import Path

from dsnnml.service.pod_identification_contracts import identification_contract_catalog


def test_actual_example_and_no_overwrite(tmp_path):
    output = tmp_path / "example"
    command = [sys.executable, "-m", "scripts.run_pod_identification_example", "--output-dir", str(output)]
    options = dict(cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=45)
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert json.loads((output / "contracts.json").read_text(encoding="utf-8")) == identification_contract_catalog()
    assert json.loads((output / "verification.json").read_text())["downloaded_model_prediction_checked"]
    assert json.loads((output / "production_run.json").read_text(encoding="utf-8"))["status"] == "succeeded"
    original = (output / "identification.zip").read_bytes()
    repeated = subprocess.run(command, **options)
    assert repeated.returncode != 0
    assert (output / "identification.zip").read_bytes() == original
