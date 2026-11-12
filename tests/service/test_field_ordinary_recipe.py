"""Producer metadata checks do not instantiate or train models."""

from copy import deepcopy

import pytest

from dsnnml.service.field_snapshot_reader import validate_field_ordinary_recipe


def fixture():
    config = {"hidden_dims": [64, 32], "dropout": .1, "seq_len": 16, "cond_dim": 2, "n_vars": 1,
              "cond_variables": ["condition_0", "condition_1"], "field_variables": ["field_0"], "pod_modes": 2}
    payload = {"history": [{"lr": .001}], "config": config, "training_evidence": {"stride": 1},
               "fit_report": {"pod_energy_captured": .995}}
    return payload, {"epochs": 1}


def test_matching_producer_and_explicit_rank():
    payload, parameters = fixture()
    before = deepcopy(payload)
    validate_field_ordinary_recipe(payload, parameters)
    payload["fit_report"]["pod_energy_captured"] = .5
    validate_field_ordinary_recipe(payload, {**parameters, "n_modes": 2})
    payload["fit_report"]["pod_energy_captured"] = .995
    assert payload == before


@pytest.mark.parametrize("key,value", [("epochs", 2), ("epochs", True), ("lr", .02), ("hidden_dims", [4]),
    ("seq_len", 2), ("stride", 3), ("dropout", .2), ("n_modes", 3), ("energy_threshold", 1.1), ("hpo", {})])
def test_changed_producer_rejected(key, value):
    payload, parameters = fixture()
    with pytest.raises(ValueError):
        validate_field_ordinary_recipe(payload, {**parameters, key: value})


def test_semantic_axes_cannot_be_relabelled():
    payload, parameters = fixture()
    payload["config"]["field_variables"] = ["pressure"]
    with pytest.raises(ValueError, match="axes"):
        validate_field_ordinary_recipe(payload, parameters)
