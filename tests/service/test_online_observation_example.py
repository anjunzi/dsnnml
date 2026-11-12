"""Execute delivered CLI; two-row CPU inference only, no training."""

import json
import subprocess
import sys
from pathlib import Path

from dsnnml.service.online_observation_contracts import observation_contract_catalog, reader_spec


def test_contract_reader_and_discovery_share_independent_specs():
    catalog = observation_contract_catalog()
    for contract in catalog["contracts"]:
        spec = reader_spec(contract["contract_id"])
        assert spec["dimensions"] == contract["dimensions"]
        assert spec["byte_limit"] == contract["byte_limit"]
        assert spec["element_limit"] == contract["element_limit"]
        spec["dimensions"]["injected"] = 3
        assert "injected" not in reader_spec(contract["contract_id"])["dimensions"]
    assert not catalog["production_order_supported"]
    assert not catalog["general_dataset_validation_supported"]


def test_actual_cli_reports_and_refuses_overwrite(tmp_path):
    output = tmp_path / "example"
    command = [sys.executable, "-m", "scripts.run_online_observation_example", "--output-dir", str(output)]
    options = dict(cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=45)
    result = subprocess.run(command, **options)
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    catalog = json.loads((output / "contracts.json").read_text(encoding="utf-8"))
    assert catalog == observation_contract_catalog()
    checked = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert checked["example_generated_predictions_with_cpu_onnx"]
    assert checked["labelled_and_unlabelled_http_checked"]
    assert not checked["api_verified_model_execution"] and not checked["training_performed"]
    labelled = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert labelled["status"] == "evaluated" and not labelled["execution_authorized"]
    original = {name: (output / name).read_bytes() for name in ("model.onnx", "request.json", "report.json")}
    repeated = subprocess.run(command, **options)
    assert repeated.returncode != 0
    assert all((output / name).read_bytes() == data for name, data in original.items())
