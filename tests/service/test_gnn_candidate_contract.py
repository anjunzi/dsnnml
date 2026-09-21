import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.gnn_incremental import (
    field_candidate_bindings,
    field_candidate_nodes,
    validate_frozen_field_recipe,
)
from dsnnml.domain.model_graph import ModelGraph


def recipe():
    root = Path(__file__).resolve().parents[2]
    graph = json.loads((root / "sample_data/minimal_field_chain/production_order.local.json").read_text(encoding="utf-8"))["recipe_snapshot"]
    graph["nodes"] = [node for node in graph["nodes"] if node["component"] != "PINNConstraint"]
    return graph


def test_fixed_recipe_accepts_budget_changes_without_mutating_parent():
    source = recipe()
    parent, child = ModelGraph.from_dict(source), copy.deepcopy(source)
    child["nodes"][1]["parameters"].update(epochs=2, batch_size=4, lr=.0001, seed=15,
                                         incremental={"parent_job_id": "parent"})
    candidate = ModelGraph.from_dict(child)
    before = parent.to_dict()
    validate_frozen_field_recipe(parent, candidate)
    assert parent.to_dict() == before
    assert [node.component for node in field_candidate_nodes(candidate)] == ["PODReducer", "GNNTopologyModel", "PODDecoder"]
    artifact = {"artifact_id": "new", "metadata": {"dataset_version": "v1"}}
    bindings = field_candidate_bindings(candidate, artifact)
    assert bindings == {"pod.snapshots": artifact, "network.conditions": artifact}
    bindings["pod.snapshots"]["metadata"]["dataset_version"] = "changed"
    assert bindings["network.conditions"]["metadata"]["dataset_version"] == artifact["metadata"]["dataset_version"] == "v1"


@pytest.mark.parametrize("problem", ["pinn", "joint", "pod_trainable", "gnn_untrainable", "decoder_trainable",
                                    "kind", "port", "output", "extra_edge", "hpo", "pod_incremental", "decoder_incremental"])
def test_unsupported_shapes_never_become_candidates(problem):
    graph = recipe()
    if problem == "pinn":
        graph["nodes"].append({"node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
                               "parameters": {"target_node": "network", "equations": []}})
    elif problem == "joint":
        graph["training_mode"] = "joint"
    elif problem == "pod_trainable":
        graph["nodes"][0]["trainable"] = True
    elif problem == "gnn_untrainable":
        graph["nodes"][1]["trainable"] = False
    elif problem == "decoder_trainable":
        graph["nodes"][2]["trainable"] = True
    elif problem == "kind":
        graph["nodes"][1]["kind"] = "transform"
    elif problem == "port":
        graph["nodes"][1]["output_ports"] = ["other"]
    elif problem == "output":
        graph["output_node"] = "network"
    elif problem == "extra_edge":
        graph["edges"].append(copy.deepcopy(graph["edges"][0]))
    elif problem == "hpo":
        graph["nodes"][1]["parameters"]["hpo"] = {}
    else:
        graph["nodes"][0 if problem == "pod_incremental" else 2].setdefault("parameters", {})["incremental"] = {}
    with pytest.raises(ValueError):
        field_candidate_nodes(ModelGraph.from_dict(graph))


@pytest.mark.parametrize("problem", ["pod_modes", "energy", "variables", "topology", "hidden", "dropout", "split", "split_seed",
                                    "patience", "decoder", "metadata", "graph_id"])
def test_frozen_settings_cannot_change_even_if_shapes_are_compatible(problem):
    graph = recipe()
    parent = ModelGraph.from_dict(copy.deepcopy(graph))
    network = graph["nodes"][1]["parameters"]
    if problem == "pod_modes":
        graph["nodes"][0]["parameters"]["n_modes"] = 2
    elif problem == "energy":
        graph["nodes"][0]["parameters"]["energy_threshold"] = .95
    elif problem == "variables":
        network["condition_variables"].reverse()
    elif problem == "topology":
        network.update(n_rings=4, n_sectors=2)
    elif problem == "hidden":
        network["hidden_dim"] *= 2
    elif problem == "dropout":
        network["dropout"] = .2
    elif problem == "split":
        network.update(train_ratio=.6, test_ratio=.25)
    elif problem == "split_seed":
        network["split_seed"] += 1
    elif problem == "patience":
        network["early_stopping_patience"] += 1
    elif problem == "decoder":
        graph["nodes"][2]["parameters"] = {"scale": 2}
    elif problem == "metadata":
        graph["metadata"]["units"] = {"pressure": "Pa"}
    else:
        graph["graph_id"] = "changed-recipe"
    with pytest.raises(ValueError, match="preserve"):
        validate_frozen_field_recipe(parent, ModelGraph.from_dict(graph))


def test_candidate_can_be_a_parent_without_inheriting_its_previous_lineage():
    graph = recipe()
    graph["nodes"][1]["parameters"]["incremental"] = {"parent_job_id": "grandparent"}
    parent = ModelGraph.from_dict(graph)
    graph["nodes"][1]["parameters"]["incremental"] = {"parent_job_id": "parent"}
    validate_frozen_field_recipe(parent, ModelGraph.from_dict(graph))
