"""Pure bounded Transformer search planning; no model or dataset construction."""

from copy import deepcopy

import pytest

from dsnnml.domain.transformer_architecture import (
    STRUCTURAL_FIELDS,
    validate_transformer_definition,
)
from dsnnml.service.anomaly_execution import _parameters
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.node_runner import NodeExecutionContext
from tests.domain.test_transformer_architecture import draft


def context(**changes):
    params = dict(sensor_variables=["temperature", "pressure"], seq_len=4, epochs=2,
                  d_model=8, n_heads=2, n_layers=1, ffn_dim=16, dropout=0., seed=17,
                  hpo=dict(search_space={"lr": [.001, .003]}, max_trials=2, timeout_seconds=30, seed=5))
    params.update(changes)
    return NodeExecutionContext(component="TransformerAnomalyDetector", node_id="anomaly", stage_id="train",
                                payload={"parameters": params})


def custom_context():
    result = context()
    params = result.payload["parameters"]
    for key in STRUCTURAL_FIELDS:
        params.pop(key, None)
    params["component_definition"] = validate_transformer_definition(draft(), require_digest=False)
    return result


def test_deterministic_owned_candidates_use_existing_execution_contract(monkeypatch):
    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector

    monkeypatch.setattr(TransformerAnomalyDetector, "__init__", lambda *a, **k: pytest.fail("model allocated"))
    source = context()
    original = deepcopy(source.parameters)
    candidates = plan_anomaly_search(source)
    assert candidates == plan_anomaly_search(source)
    assert {p["lr"] for p in candidates} == {.001, .003}
    assert all(p["seed"] == 17 and "hpo" not in p for p in candidates)
    for candidate in candidates:
        execution = NodeExecutionContext(component=source.component, node_id="anomaly", stage_id="train",
                                         payload={"parameters": candidate})
        assert _parameters(execution) == candidate
    candidates[0]["sensor_variables"].append("new")
    assert source.parameters == original and len(candidates[1]["sensor_variables"]) == 2
    with pytest.raises(ValueError, match="unknown anomaly"):
        _parameters(source)  # public executor still rejects hpo


def test_complete_custom_definitions_are_not_flattened_into_recipe():
    source = custom_context()
    first = source.parameters["component_definition"]
    other = draft()
    other["component_id"] = "custom:transformer-wider"
    other["architecture"]["d_model"] = 16
    second = validate_transformer_definition(other, require_digest=False)
    source.payload["parameters"]["hpo"]["search_space"] = {"component_definition": [first, second]}
    candidates = plan_anomaly_search(source)
    assert {p["component_definition"]["component_id"] for p in candidates} == {
        "custom:transformer-small", "custom:transformer-wider"}
    assert all(not set(STRUCTURAL_FIELDS) & set(p) for p in candidates)
    for candidate in candidates:
        resolved = _parameters(NodeExecutionContext(component=source.component, node_id="anomaly", stage_id="train",
                                                   payload={"parameters": candidate}))
        assert resolved["d_model"] == candidate["component_definition"]["architecture"]["d_model"]


@pytest.mark.parametrize("space", [{"threshold_quantile": [.9]}, {"seq_len": [8]}, {"seed": [42]},
    {"lr": [True]}, {"lr": [1, 1.]}, {"lr": [float("nan")]}, {"batch_size": [0]},
    {"d_model": [8, 7]}, {"n_heads": [3]}, {"dropout": [.9]}, {"n_layers": [9]},
    {"lr": []}, {"lr": [.001] * 17}])
def test_bad_or_non_training_choices_rejected_even_if_not_sampled(space):
    source = context()
    source.payload["parameters"]["hpo"].update(search_space=space, max_trials=1)
    with pytest.raises(ValueError):
        plan_anomaly_search(source)


@pytest.mark.parametrize("field,value", [("max_trials", True), ("max_trials", 17), ("timeout_seconds", 0),
    ("timeout_seconds", 10 ** 1000), ("seed", -1), ("workers", 2), ("repetitions", {})])
def test_search_contract_bounds(field, value):
    source = context()
    source.payload["parameters"]["hpo"][field] = value
    with pytest.raises(ValueError):
        plan_anomaly_search(source)


def test_budget_product_and_architecture_size():
    with pytest.raises(ValueError, match="epoch"):
        plan_anomaly_search(context(epochs=129))
    source = context()
    source.payload["parameters"]["hpo"]["search_space"] = {
        "lr": [i / 10000 for i in range(1, 17)], "batch_size": list(range(1, 17)), "dropout": [0., .1]}
    with pytest.raises(ValueError, match="product"):
        plan_anomaly_search(source)
    with pytest.raises(ValueError, match="budget"):
        plan_anomaly_search(context(d_model=512, n_heads=16, n_layers=8, ffn_dim=2048))


def test_component_identity_cannot_mean_two_structures():
    source = custom_context()
    other = draft()
    other["architecture"]["d_model"] = 16
    conflicting = validate_transformer_definition(other, require_digest=False)
    source.payload["parameters"]["hpo"].update(search_space={"component_definition": [conflicting]}, max_trials=1)
    with pytest.raises(ValueError, match="conflicting definitions"):
        plan_anomaly_search(source)
