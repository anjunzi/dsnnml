"""Custom LSTM fixed-physics graph contracts; no training or device discovery."""

from copy import deepcopy

import pytest

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.domain.lstm_incremental import lstm_candidate_node, validate_frozen_lstm_recipe
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.training_capabilities import training_capabilities
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from tests.domain.test_lstm_architecture import draft
from tests.domain.test_lstm_incremental import recipe


def custom_recipe():
    raw = recipe()
    parameters = raw["nodes"][0]["parameters"]
    parameters.pop("hidden_dims")
    parameters["component_definition"] = validate_lstm_definition(draft(), require_digest=False)
    return raw


def compile_recipe(raw):
    graph = ModelGraph.from_dict(raw)
    return GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("interval", [0, 1])
def test_custom_fixed_physics_graph_and_frozen_identity(reverse, interval):
    raw = custom_recipe()
    raw["nodes"][0]["parameters"]["checkpoint_interval_batches"] = interval
    if reverse:
        raw["nodes"].reverse()
    original = deepcopy(raw)
    profile = compile_recipe(raw)
    assert profile.graph_native_blackbox
    lstm_candidate_node(profile.graph)
    assert raw == original
    child = deepcopy(raw)
    network = next(node for node in child["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"].update(epochs=2, seed=17, lr=.0001)
    validate_frozen_lstm_recipe(profile.graph, ModelGraph.from_dict(child))
    report = training_capabilities(profile)
    assert "physics_rules_and_weight" in str(report)
    definition = network["parameters"]["component_definition"]
    definition.pop("definition_sha256")
    definition["component_version"] = "changed"
    network["parameters"]["component_definition"] = validate_lstm_definition(definition, require_digest=False)
    with pytest.raises(ValueError, match="preserve"):
        validate_frozen_lstm_recipe(profile.graph, ModelGraph.from_dict(child))


@pytest.mark.parametrize("mode", ["digest", "duplicate", "variable", "rule", "input_only", "dynamic", "weight", "target", "hpo", "parallel_structure"])
def test_custom_physics_invalid_graph_rejected(mode):
    raw = custom_recipe()
    network, physics = raw["nodes"]
    if mode == "digest":
        network["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif mode == "duplicate":
        extra = deepcopy(physics)
        extra["node_id"] = "extra"
        raw["nodes"].append(extra)
    elif mode == "variable":
        network["parameters"]["output_variables"] = ["other"]
    elif mode == "rule":
        physics["parameters"]["equations"] = ["arbitrary_pde"]
    elif mode == "input_only":
        physics["parameters"]["equations"] = ["mass_conservation"]
    elif mode == "dynamic":
        physics["parameters"]["weight_strategy"] = "gradnorm"
    elif mode == "weight":
        physics["parameters"]["lambda_pde"] = 0
    elif mode == "target":
        physics["parameters"]["target_node"] = "physics"
    elif mode == "hpo":
        network["parameters"]["hpo"] = {}
    else:
        network["parameters"]["hidden_dims"] = [8, 4]
    with pytest.raises(ValueError):
        compile_recipe(raw)


@pytest.mark.parametrize("device", ["auto", "gpu", "cuda:0"])
def test_custom_physics_cpu_only(device):
    raw = custom_recipe()
    with pytest.raises(ComputeDeviceError, match="CPU"):
        ensure_candidate_device(raw, device)
