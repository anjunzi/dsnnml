"""Custom unequal-width LSTM plus fixed rules; each CPU fit <= two epochs."""

import json

import torch

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from tests.domain.test_lstm_architecture import draft
from tests.service import test_lstm_candidate_api as base
from tests.service.test_lstm_pinn_candidate_api import body
from tests.service.test_lstm_pinn_candidate_api import request as physics_request


def request(root, seed=0):
    value = physics_request(root, seed)
    network = next(node for node in value["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    for name in ("hidden_dims", "dropout", "attention_heads"):
        network["parameters"].pop(name, None)
    definition = draft()
    definition["architecture"]["dropout"] = .3
    network["parameters"]["component_definition"] = validate_lstm_definition(definition, require_digest=False)
    return value


def assert_snapshots(root):
    paths = list((root / "jobs").glob("*/lstm/lstm_blackbox.pt"))
    assert paths
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        definition = payload["model_config"]["component_definition"]
        assert definition["architecture"]["hidden_dims"] == [8, 4]
        assert definition["architecture"]["dropout"] == .3
        assert payload["preprocessing"]["pinn_enabled"]
        assert payload["preprocessing"]["pinn_equations"] == ["temperature_bound", "mass_conservation"]
        card = json.loads((path.parent.parent / "card.json").read_text(encoding="utf-8"))
        assert card["physics"]["constraint_warnings"] == []
        assert set(card["physics"]["constraint_residuals"]) == {"temperature_bound", "mass_conservation"}


def test_custom_physics_spawn_candidate_and_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "_request", request)
    monkeypatch.setattr(base, "_body", body)
    base.test_lstm_parent_preview_candidate_assessment_and_retrain_chain(tmp_path, "cpu")
    assert_snapshots(tmp_path)


def test_custom_physics_candidate_owned_epoch(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "_request", request)
    monkeypatch.setattr(base, "_body", body)
    base.test_candidate_new_orders_do_not_resume_other_orders_but_retry_own_epoch(tmp_path, monkeypatch, "cpu")
    assert_snapshots(tmp_path)
