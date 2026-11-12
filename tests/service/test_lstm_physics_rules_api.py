"""One-epoch synthetic CPU parent/candidate pairs for each remaining rule form."""

import hashlib
import math

import onnx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_pinn_candidate_api import request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("case,formulation", [
    ("thrust_monotonicity", "batch_final_step_monotonicity"),
    ("sfc_consistency", "relative_sfc_balance"),
    ("energy_band", "implied_fuel_air_ratio_band"),
    ("energy_strict", "relative_energy_balance"),
])
def test_rule_parent_preview_candidate_and_delivery(tmp_path, case, formulation):
    raw = request(tmp_path)
    path = tmp_path / "windows.parquet"
    frame = pd.read_parquet(path)
    frame["T3"] += 200
    frame["W_air"] = 20.
    frame["F"] = 10 * frame["Wf"] + 2
    frame["SFC"] = frame["Wf"] / frame["F"]
    frame["T4"] = frame["T3"] + frame["Wf"] * 42.8e6 * .98 / (20 * 1100)
    inputs, outputs = {
        "thrust_monotonicity": (["Wf"], ["F"]),
        "sfc_consistency": (["Wf"], ["F", "SFC"]),
        "energy_band": (["T3"], ["T4"]),
        "energy_strict": (["T3", "Wf", "W_air"], ["T4"]),
    }[case]
    # No unused airflow column can accidentally select the strict formula.
    frame = frame[inputs + outputs]
    frame.to_parquet(path)
    equation = "energy_conservation" if case.startswith("energy_") else case
    physics, network = raw["recipe_snapshot"]["nodes"]
    physics["parameters"].update(equations=[equation], lambda_pde=.001)
    network["parameters"].update(input_variables=inputs, output_variables=outputs, epochs=1,
        variable_units={"T3": "K", "T4": "K", "Wf": "kg/s", "W_air": "kg/s", "F": "N", "SFC": "kg/(N*s)"})
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        parent, _ = _submit(client, raw)
        frame[outputs[0]] += .01
        added = tmp_path / "new.parquet"
        frame.to_parquet(added)
        candidate = {"artifact": {"artifact_id": "new", "uri": added.as_uri(), "kind": "dataset",
            "format": "parquet", "checksum": "sha256:" + hashlib.sha256(added.read_bytes()).hexdigest(),
            "metadata": {"contract_id": "timeseries-supervised-v1", "dataset_version": "new",
                         "input_variables": inputs, "output_variables": outputs}},
            "epochs": 1, "batch_size": 8, "lr": .0001, "seed": 7, "device": "cpu", "reason": "rule smoke"}
        report = client.post(f"/jobs/{parent}/candidates/validate", json=candidate)
        assert report.status_code == 200 and report.json()["eligible"], report.text
        submitted = client.post(f"/jobs/{parent}/candidates", json=candidate)
        assert submitted.status_code == 202, submitted.text
        child = submitted.json()["job_id"]
        status = _wait(client, child)
        assert status["status"] == "succeeded", status.get("error")
        card = client.get(f"/jobs/{child}/card").json()
        details = card["physics"]["constraint_details"]
        assert details == status["summary"]["constraint_details"]
        assert len(details) == 1 and details[0]["formulation"] == formulation
        assert details[0]["included_in_training_penalty"] and details[0]["depends_on_predictions"]
        assert details[0]["description_zh"]
        assert card["physics"]["constraint_warnings"] == []
        assert math.isfinite(card["physics"]["constraint_residuals"][equation])
        assert not status["summary"]["incremental"]["auto_publish"]
        onnx.checker.check_model(onnx.load_from_string(client.get(f"/jobs/{child}/model").content))
