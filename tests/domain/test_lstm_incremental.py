"""Pure recipe validation; no dataset, model allocation or training."""

import copy

import pytest

from dsnnml.domain.lstm_incremental import (
    lstm_candidate_node,
    validate_frozen_lstm_recipe,
)
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.candidate_parent import candidate_recipe


def recipe():
    return {"graph_id": "lstm-physics", "name": "LSTM physics", "output_node": "network",
            "nodes": [
                {"node_id": "network", "component": "LSTMBlackbox", "kind": "neural_network",
                 "trainable": True, "input_ports": ["training_data"], "output_ports": ["predictions"],
                 "parameters": {"input_variables": ["T3"], "output_variables": ["T4"],
                                "hidden_dims": [4], "seq_len": 2, "epochs": 1, "batch_size": 2}},
                {"node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
                 "parameters": {"target_node": "network", "equations": ["temperature_bound"],
                                "lambda_pde": .1, "weight_strategy": "fixed"}}]}


def test_candidate_construction_freezes_parent_without_order_assumption():
    parent = recipe()
    parent["nodes"].reverse()
    before = copy.deepcopy(parent)
    child = candidate_recipe({"recipe_snapshot": parent}, "parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, {"epochs": 2, "batch_size": 4, "lr": .001, "seed": 3, "reason": "new data"})
    child["nodes"].reverse()
    validate_frozen_lstm_recipe(ModelGraph.from_dict(parent), ModelGraph.from_dict(child))
    network = lstm_candidate_node(ModelGraph.from_dict(child))
    assert network.parameters["epochs"] == 2
    assert network.parameters["incremental"]["parent_job_id"] == "parent"
    assert parent == before


@pytest.mark.parametrize("field,value", [
    ("lambda_pde", 0), ("lambda_pde", True), ("lambda_pde", float("inf")),
    ("lambda_pde", 10 ** 500), ("target_node", "physics"), ("weight_strategy", "gradnorm"),
    ("equations", []), ("equations", [None]), ("equations", ["temperature_bound "]),
    ("equations", ["temperature_bound", "temperature_bound"]), ("extra", True),
])
def test_bad_physics_contract_rejected(field, value):
    raw = recipe()
    raw["nodes"][1]["parameters"][field] = value
    with pytest.raises(ValueError):
        lstm_candidate_node(ModelGraph.from_dict(raw))


@pytest.mark.parametrize("target,field,value", [
    ("network", "hidden_dims", [8]), ("network", "input_variables", ["T3", "other"]),
    ("network", "variable_units", {"T3": "C"}), ("network", "stride", 2),
    ("network", "train_ratio", .7), ("physics", "lambda_pde", .2),
    ("physics", "equations", ["energy_conservation"]),
])
def test_behavior_changes_cannot_hide_in_candidate(target, field, value):
    parent = recipe()
    child = copy.deepcopy(parent)
    next(node for node in child["nodes"] if node["node_id"] == target)["parameters"][field] = value
    with pytest.raises(ValueError, match="preserve"):
        validate_frozen_lstm_recipe(ModelGraph.from_dict(parent), ModelGraph.from_dict(child))


@pytest.mark.parametrize("mutation", ["duplicate", "trainable", "ports", "joint", "hpo", "custom"])
def test_unsupported_graphs_remain_rejected(mutation):
    raw = recipe()
    if mutation == "duplicate":
        duplicate = copy.deepcopy(raw["nodes"][1])
        duplicate["node_id"] = "physics2"
        raw["nodes"].append(duplicate)
    elif mutation == "trainable":
        raw["nodes"][1]["trainable"] = True
    elif mutation == "ports":
        raw["nodes"][1]["input_ports"] = ["data"]
    elif mutation == "joint":
        raw["training_mode"] = "joint"
    elif mutation == "hpo":
        raw["nodes"][0]["parameters"]["hpo"] = {}
    else:
        raw["nodes"][0]["parameters"]["component_definition"] = {}
    with pytest.raises(ValueError):
        lstm_candidate_node(ModelGraph.from_dict(raw))


def test_standalone_lstm_keeps_its_candidate_contract():
    raw = recipe()
    raw["nodes"].pop()
    assert lstm_candidate_node(ModelGraph.from_dict(raw)).node_id == "network"
