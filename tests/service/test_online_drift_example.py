import json
import subprocess
import sys
from pathlib import Path

from dsnnml.service.online_drift_contracts import drift_contract_catalog, reader_spec


def test_discovery_spec_is_independent():
    catalog = drift_contract_catalog()
    assert catalog["reader"] == reader_spec()
    catalog["reader"]["dimensions"]["bad"] = 3
    assert "bad" not in reader_spec()["dimensions"]
    assert catalog["policy"]["thresholds"]["default"] is None
    assert not catalog["training"] and not catalog["model_binding_verified"]


def test_actual_cli_and_overwrite_refusal(tmp_path):
    output = tmp_path / "example"
    command = [sys.executable, "-m", "scripts.run_online_drift_example", "--output-dir", str(output)]
    options = dict(cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=60)
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert json.loads((output / "contracts.json").read_text(encoding="utf-8")) == drift_contract_catalog()
    checked = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert checked["three_statuses_http_checked"] and checked["created_jobs"] == 0
    assert not checked["training_performed"] and not checked["business_threshold_calibrated"]
    before = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    repeated = subprocess.run(command, **options)
    assert repeated.returncode != 0
    assert all((output / name).read_bytes() == data for name, data in before.items())
