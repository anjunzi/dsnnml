"""CPU construction and snapshot identity, without optimizer or training."""

import copy

import pytest
import torch

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.models.lstm_designed import build_designed_lstm
from dsnnml.service.lstm_snapshot import (
    model_configuration,
    save_lstm_snapshot,
    validate_lstm_snapshot,
)
from tests.domain.test_lstm_architecture import draft


def build(raw=None, **extra):
    return build_designed_lstm(validate_lstm_definition(raw or draft(), require_digest=False),
                              input_variables=["x"], output_variables=["y"], seq_len=4, **extra)


def test_constructor_matches_existing_model_and_owns_definition():
    raw = draft()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        designed = build(raw)
        torch.manual_seed(123)
        original = LSTMBlackbox(LSTMBlackboxConfig(input_dim=1, output_dim=1,
            hidden_dims=[8, 4], dropout=0, seq_len=4))
    assert all(torch.equal(v, original.state_dict()[k]) for k, v in designed.state_dict().items())
    raw["architecture"]["hidden_dims"][0] = 12
    assert designed.config.hidden_dims == [8, 4]
    assert "component_definition" not in model_configuration(original)


def test_snapshot_binds_component_identity_even_when_weights_have_same_shape(tmp_path):
    model = build()
    config = model_configuration(model)
    path = tmp_path / "model.pt"
    identity = {"kind": "lstm-window-tensors-v1", "sha256": "a" * 64}
    save_lstm_snapshot(path, model, {}, identity)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    validate_lstm_snapshot(payload, config, {}, model.state_dict())
    raw = draft()
    raw["component_version"] = "2"
    other = build(raw)
    with pytest.raises(ValueError, match="structure"):
        validate_lstm_snapshot(payload, model_configuration(other), {}, other.state_dict())
    changed = copy.deepcopy(config)
    changed.pop("component_definition")
    with pytest.raises(ValueError, match="structure"):
        validate_lstm_snapshot(payload, changed, {}, model.state_dict())


@pytest.mark.parametrize("stats", [{"hidden_dims": [4]}, {"input_mean": [0]},
    {"input_mean": [0], "input_std": [0], "output_mean": [0], "output_std": [1]}])
def test_invalid_statistics_cannot_override_structure(stats):
    with pytest.raises(ValueError):
        build(statistics=stats)


def test_conflicts_and_mutation_rejected():
    model = build()
    model.config.dropout = .2
    with pytest.raises(ValueError, match="differs"):
        model_configuration(model)


@pytest.mark.parametrize("value", [{"hidden_dims": [4]}, {}, None, False])
def test_removed_structural_keyword(value):
    with pytest.raises(TypeError, match="structural_overrides"):
        build(structural_overrides=value)
