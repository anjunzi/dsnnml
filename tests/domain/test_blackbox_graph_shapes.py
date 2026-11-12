"""Actual standalone LSTM graph/constraint grouping, no model or file reads."""

import copy

import pytest

from dsnnml.domain.graph_shapes import infer_graph_shapes as _infer
from tests.domain.test_lstm_custom_physics import custom_recipe
from tests.domain.test_lstm_incremental import recipe


def infer_graph_shapes(graph, **kwargs):
    return _infer(graph, **kwargs)


def body(custom=False):
    raw = custom_recipe() if custom else recipe()
    raw["nodes"][0]["parameters"].update(input_variables=["Wf", "T3", "W_air"], output_variables=["F", "T4", "SFC"])
    raw["nodes"][1]["parameters"]["equations"] = ["temperature_bound", "mass_conservation", "energy_conservation", "sfc_consistency", "thrust_monotonicity"]
    return dict(graph=raw, task_dimensions={"batch": 3})


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_graph_reuses_model_kernel_and_actual_factory_mode(custom, reverse):
    from dsnnml.domain.blackbox_rules import blackbox_graph_rule_spec
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.blackbox_execution import _pinn_config, blackbox_constraints

    request = body(custom)
    if reverse:
        request["graph"]["nodes"].reverse()
    before = copy.deepcopy(request)
    result = infer_graph_shapes(**request)
    assert result["valid"], result
    assert request == before
    assert result["output_shapes"] == {"predictions": [3, 2, 3]}
    assert result["mode"] == "forward" and result["execution_shape"] == "blackbox"
    assert len(result["nodes"]) == 1 and result["edges"] == []
    assert result["parameter_count"] == result["nodes"][0]["call"]["parameter_count"]
    calculation = result["constraints"][0]["calculation"]
    assert calculation["strict_rules"] == custom
    assert ("mass_conservation" in calculation["training_equations"]) != custom
    graph = ModelGraph.from_dict(request["graph"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    pinn = _pinn_config(profile, "network")
    spec = blackbox_graph_rule_spec(graph, "network")
    assert pinn.equations == spec["equations"] and pinn.lambda_pde == spec["lambda_pde"]
    network = next(n for n in graph.nodes if n.component == "LSTMBlackbox")
    # Use the exact service selector, not an independently guessed strict flag.
    from types import SimpleNamespace
    cfg = SimpleNamespace(model=SimpleNamespace(primary=SimpleNamespace(config=network.parameters), pinn=pinn))
    bundle = blackbox_constraints(cfg, network.parameters["input_variables"], network.parameters["output_variables"])
    assert calculation["training_equations"] == [rule.name for rule in bundle.training_constraints]


def test_ordinary_multiple_nodes_merge_once_and_preserve_missing_rule_warning():
    request = body()
    physics = request["graph"]["nodes"][1]
    physics["parameters"]["equations"] = [" temperature_bound ", "mass_conservation"]
    duplicate = copy.deepcopy(physics)
    duplicate["node_id"] = "other"
    duplicate["parameters"]["equations"] = ["temperature_bound", "unknown"]
    request["graph"]["nodes"].append(duplicate)
    result = infer_graph_shapes(**request)
    assert result["valid"], result
    assert len(result["constraints"]) == 1
    group = result["constraints"][0]
    assert group["source_node_ids"] == ["physics", "other"]
    assert group["equations"] == ["temperature_bound", "mass_conservation", "unknown"]
    assert len(group["calculation"]["warnings"]) == 1
    assert len([layer for layer in group["calculation"]["layers"] if layer["call_group"] == "training_penalty"]) == 3
    duplicate["parameters"]["lambda_pde"] = .2
    assert not infer_graph_shapes(**request)["valid"]


def test_default_window_and_no_fake_dataset_window_count():
    request = body()
    request["graph"]["nodes"] = request["graph"]["nodes"][:1]
    request["graph"]["nodes"][0]["parameters"].pop("seq_len")
    request["input_shapes"] = {"network.training_data.input_variables": [30, 3]}
    result = infer_graph_shapes(**request)
    assert result["valid"], result
    assert result["output_shapes"] == {"predictions": [3, 200, 3]}
    assert result["constraints"] == [] and result["split_sizes"] == result["window_counts"] == {}
    assert result["data_shapes"]["network.training_data.output_variables"] == [30, 3]
    assert not result["dispatch_authorized"]


@pytest.mark.parametrize("case", ["mode", "rank", "rows", "columns", "unknown", "strict_unknown", "zero", "no_prediction"])
def test_graph_invalid_contracts_do_not_become_valid_shape(case):
    request = body(case in {"strict_unknown", "zero", "no_prediction"})
    if case == "mode":
        request["mode"] = "step"
    elif case == "rank":
        request["task_dimensions"]["pod_modes"] = 2
    elif case == "rows":
        request["input_shapes"] = {"network.training_data.input_variables": [10, 3], "network.training_data.output_variables": [11, 3]}
    elif case == "columns":
        request["input_shapes"] = {"network.training_data.input_variables": [10, 4]}
    elif case == "unknown":
        request["graph"]["nodes"][0]["parameters"]["imaginary_parameter"] = 10
    elif case == "strict_unknown":
        request["graph"]["nodes"][1]["parameters"]["equations"] = ["unknown"]
    elif case == "zero":
        request["graph"]["nodes"][1]["parameters"]["lambda_pde"] = 0
    else:
        request["graph"]["nodes"][1]["parameters"]["equations"] = ["mass_conservation"]
    result = infer_graph_shapes(**request)
    assert not result["valid"] and result["error_items"] and not result["dispatch_authorized"]
