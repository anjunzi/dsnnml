"""Readonly physical shape/latent semantics; no model allocation."""

import copy

import pytest

from dsnnml.domain.cnn_features import cnn_feature_contract
from tests.domain.test_cnn_architecture import definition


def structure(custom=False):
    result = {"input_variables": ["temperature", "pressure"], "output_variables": ["power"],
              "grid_height": 3, "grid_width": 4}
    if custom:
        result["component_definition"] = definition()
    return result


@pytest.mark.parametrize("custom,features", [(False, 32), (True, 6)])
def test_pool_width_not_regression_or_hidden_head_width(custom, features):
    raw = structure(custom)
    before = copy.deepcopy(raw)
    contract = cnn_feature_contract(raw)
    assert raw == before
    assert contract["input_shape"] == [None, 2, 3, 4]
    assert contract["flat_input_shape"] == [None, 24]
    assert contract["output_shape"] == [None, features]
    assert contract["regression_output_variables"] == ["power"]
    assert not contract["production_port_available"] and not contract["composition_training_supported"]
    assert not contract["weights_verified"] and not contract["output_denormalization"]
    contract["input_variables"].append("extra")
    assert raw == before


@pytest.mark.parametrize("key,value", [("input_variables", []), ("input_variables", ["x", " x "]),
    ("output_variables", [False]), ("grid_height", True), ("grid_width", 1),
    ("channels", []), ("channels", [True]), ("kernel_size", 2), ("kernel_size", True),
    ("hpo", {}), ("epochs", 2), ("incremental", {}), ("checkpoint_path", "external.pt")])
def test_invalid_or_nonstructural_parameters_rejected(key, value):
    raw = structure()
    raw[key] = value
    with pytest.raises(ValueError):
        cnn_feature_contract(raw)


def test_definition_digest_and_competing_structure_are_rejected():
    raw = structure(True)
    raw["channels"] = [6]
    with pytest.raises(ValueError):
        cnn_feature_contract(raw)
    raw.pop("channels")
    raw["component_definition"]["architecture"]["global_pool"] = "max"
    with pytest.raises(ValueError, match="digest"):
        cnn_feature_contract(raw)
