"""Minimal CPU physics candidates, including real spawn and owned epoch recovery."""

import copy

import onnx
import pandas as pd
import pytest

from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from tests.service import test_lstm_candidate_api as base
from tests.service.test_lstm_snapshot_api import _request as base_request


def request(root, seed=0):
    raw = base_request(root, seed)
    path = root / "windows.parquet"
    frame = pd.read_parquet(path).rename(columns={"speed": "T3", "fuel": "Wf", "thrust": "T4"})
    frame.to_parquet(path)
    network = raw["recipe_snapshot"]["nodes"][0]
    network["parameters"].update(input_variables=["T3", "Wf"], output_variables=["T4"],
                                 variable_units={"T3": "K", "T4": "K", "Wf": "kg/s"})
    raw["recipe_snapshot"]["nodes"].insert(0, {
        "node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
        "parameters": {"target_node": "network", "equations": ["temperature_bound", "mass_conservation"],
                       "lambda_pde": .1, "weight_strategy": "fixed"}})
    raw["device"] = "cpu"
    return raw


def artifact(path, version):
    result = base._artifact(path, version)
    result["metadata"].update(input_variables=["T3", "Wf"], output_variables=["T4"])
    return result


def body(root):
    original = root / "windows.parquet"
    frame = pd.read_parquet(original)
    frame["T4"] += .5
    new = root / "new.parquet"
    frame.to_parquet(new)
    frame["T4"] += .2
    evaluation = root / "evaluation.parquet"
    frame.to_parquet(evaluation)
    return {"artifact": artifact(new, "new"), "reason": "physical candidate",
            "epochs": 2, "batch_size": 8, "lr": .0001, "seed": 19,
            "assessment": {"retention_data": artifact(original, "old"),
                           "adaptation_data": artifact(evaluation, "evaluation")}}


def test_physics_candidate_spawn_assessment_and_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "_request", request)
    monkeypatch.setattr(base, "_body", body)
    base.test_lstm_parent_preview_candidate_assessment_and_retrain_chain(tmp_path, "cpu")
    import json

    snapshots = list((tmp_path / "jobs").glob("*/lstm/lstm_blackbox.pt"))
    assert len(snapshots) == 3
    import torch

    for path in snapshots:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert payload["preprocessing"]["pinn_enabled"] is True
        assert payload["preprocessing"]["pinn_equations"] == ["temperature_bound", "mass_conservation"]
        card = json.loads((path.parent.parent / "card.json").read_text(encoding="utf-8"))
        assert card["physics"]["constraint_warnings"] == []
        assert set(card["physics"]["constraint_residuals"]) == {"temperature_bound", "mass_conservation"}
        onnx.checker.check_model(str(path.parent.parent / "onnx/blackbox_step.onnx"))


def test_physics_candidate_failure_resumes_only_owned_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "_request", request)
    monkeypatch.setattr(base, "_body", body)
    base.test_candidate_new_orders_do_not_resume_other_orders_but_retry_own_epoch(tmp_path, monkeypatch, "cpu")


@pytest.mark.parametrize("device", ["gpu", "cuda:0", "auto"])
def test_physics_candidate_non_cpu_rejected_without_probe(device):
    raw = {"nodes": [{"component": "LSTMBlackbox", "parameters": {"incremental": {}}},
                     {"component": "PINNConstraint", "parameters": {}}]}
    before = copy.deepcopy(raw)
    with pytest.raises(ComputeDeviceError, match="CPU"):
        ensure_candidate_device(raw, device)
    assert raw == before


@pytest.mark.parametrize("mutation", [None, "weight", "equation", "disabled"])
def test_physics_snapshot_must_match_frozen_parent(tmp_path, mutation):
    from dsnnml.service.lstm_incremental import validate_lstm_parent
    from tests.service.test_lstm_incremental import _new_data, _parent

    _, model, preprocessing, payload, _ = _parent(tmp_path)
    configuration = payload["model_config"]
    configuration["input_variables"] = ["T3", "Wf"]
    configuration["output_variables"] = ["T4"]
    preprocessing.update(pinn_enabled=True, pinn_equations=["temperature_bound"], pinn_lambda=.1)
    payload["preprocessing"] = copy.deepcopy(preprocessing)
    _, fingerprint = _new_data()
    if mutation == "weight":
        preprocessing["pinn_lambda"] = .2
    elif mutation == "equation":
        preprocessing["pinn_equations"] = ["energy_conservation"]
    elif mutation == "disabled":
        preprocessing["pinn_enabled"] = False
    if mutation is None:
        assert validate_lstm_parent(payload, configuration, preprocessing, model.state_dict(), fingerprint) is payload["state_dict"]
    else:
        with pytest.raises(ValueError, match="preprocessing mismatch"):
            validate_lstm_parent(payload, configuration, preprocessing, model.state_dict(), fingerprint)
