"""Fixed graph meaning, not arbitrary DAG acceptance or renamed tensor wires."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dsnnml.domain.graph_shapes import infer_graph_shapes
from tests.domain.test_gnn_model_shapes import parameters


def graph(aggregator="sage", designed=False, rank=2, physics=False, variables=1):
    params = parameters(aggregator, designed)
    params.update(field_variables=["v" + str(i) for i in range(variables)], n_vars=variables, epochs=2)
    nodes = [dict(node_id="pod", component="PODReducer", kind="reduction", trainable=False,
        input_ports=["snapshots"], output_ports=["coefficients"], parameters=dict(n_modes=rank, energy_threshold=.99)),
        dict(node_id="network", component="GNNTopologyModel", kind="neural_network", trainable=True,
        input_ports=["coefficients", "conditions"], output_ports=["predicted_coefficients"], parameters=params),
        dict(node_id="decode", component="PODDecoder", kind="reconstruction", trainable=False,
        input_ports=["coefficients"], output_ports=["reconstructed_field"], parameters={})]
    if physics:
        nodes.append(dict(node_id="physics", component="PINNConstraint", kind="physics_constraint", parameters=dict(
            target_node="network", equations=["mass_conservation", "momentum_conservation"], lambda_pde=.1)))
    return dict(schema_version="1.0", graph_id="field-shape", name="固定场图", nodes=nodes, edges=[
        dict(source_node="pod", source_port="coefficients", target_node="network", target_port="coefficients"),
        dict(source_node="network", source_port="predicted_coefficients", target_node="decode", target_port="coefficients")],
        output_node="decode", training_mode="staged", metadata={})


@pytest.mark.parametrize("aggregator,designed", [("sage", False), ("gat", False), ("sage", True), ("gat", True)])
@pytest.mark.parametrize("variables", [1, 2])
def test_actual_cpu_composition_and_parameter_ownership(aggregator, designed, variables):
    import torch

    from dsnnml.domain.gnn_architecture import resolve_gnn_parameters
    from dsnnml.models.gnn_designed import bind_gnn_definition
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducer

    raw = graph(aggregator, designed, variables=variables)
    original = copy.deepcopy(raw)
    result = infer_graph_shapes(raw, {"batch": 3}, {"pod.snapshots": [20, 6 * variables], "network.conditions": [20, 2]})
    assert result["valid"] and result["shape_status"] == "exact", result
    assert raw == original and result["split_sizes"] == dict(train=14, validation=3, holdout=3)
    generator = torch.Generator().manual_seed(4)
    fields = torch.randn(20, 6 * variables, generator=generator)
    pod, _ = PODReducer.fit(fields[:14], n_modes=2)
    params = resolve_gnn_parameters(raw["nodes"][1]["parameters"])
    config = GNNTopologyConfig(cond_dim=2, n_rings=2, n_sectors=3, n_vars=variables,
        pod_modes=2, field_dim=6 * variables, hidden_dim=params["hidden_dim"], n_layers=params["n_layers"],
        dropout=params["dropout"], aggregator=params["aggregator"], n_heads=params["n_heads"], attn_leaky_slope=params["attn_leaky_slope"])
    if designed:
        bind_gnn_definition(config, params["component_definition"])
    model = GNNTopologyModel(config).attach_pod(pod).eval()
    conditions = torch.randn(3, 2, generator=generator)
    target, predicted = pod.encode(fields[:3]), model(conditions)
    decoded = pod.decode(predicted)
    torch.testing.assert_close(decoded, model.reconstruct(conditions))
    assert result["input_shapes"] == {"conditions": list(conditions.shape)}
    assert result["output_shapes"] == {"reconstructed_field": list(decoded.shape)}
    assert result["nodes"][0]["call"]["output_shapes"]["coefficients"] == list(target.shape)
    assert result["nodes"][1]["call"]["output_shapes"]["coefficients"] == list(predicted.shape)
    assert result["nodes"][2]["call"]["output_shapes"]["reconstruction"] == list(decoded.shape)
    assert result["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert sum(node["call"]["parameter_count"] for node in result["nodes"]) == result["parameter_count"]
    assert all(link["basis_shape"] == list(pod.basis.shape) for link in result["basis_links"])
    torch.testing.assert_close(model.basis, pod.basis)
    assert result["edges"][0]["role"] == "training_supervision"
    assert result["edges"][1]["role"] == "inference_dataflow"
    assert [edge["transport"] for edge in result["edges"]] == ["pod_checkpoint", "gnn_checkpoint"]
    assert all(edge["source_shape"] == edge["target_shape"] == [3, 2] and edge["adapter"] is None for edge in result["edges"])
    assert result["nodes"][1]["shape_ignored_parameters"] == ["epochs"]


def test_unknown_rank_propagates_through_all_nodes_even_when_final_dimension_known():
    result = infer_graph_shapes(graph(rank=None), input_shapes={"pod.snapshots": [10, 6]})
    assert result["valid"] and result["shape_status"] == "data_dependent"
    assert result["parameter_count"] is None and result["output_shapes"] == {"reconstructed_field": ["B", 6]}
    assert all(edge["source_shape"] == edge["target_shape"] == ["B", "R"] for edge in result["edges"])
    assert result["data_shapes"]["network.conditions"] == [10, 2]
    assert result["split_sizes"] == dict(train=7, validation=1, holdout=2)
    assert "R≤6" in result["data_dependencies"]["R"]
    assert infer_graph_shapes(graph(rank=None), {"pod_modes": 3})["nodes"][1]["call"]["output_shapes"] == {"coefficients": ["B", 3]}


@pytest.mark.parametrize("designed", [False, True])
def test_constraint_is_actual_scalar_training_loss_not_forward(designed):
    import torch

    from dsnnml.training.fixed_field_physics import FixedFieldPhysics

    result = infer_graph_shapes(graph(designed=designed, physics=True), {"batch": 2})
    assert result["valid"] and len(result["nodes"]) == 3 and len(result["constraints"]) == 1
    constraint = result["constraints"][0]
    loss = FixedFieldPhysics(dict(enabled=True, equations=constraint["equations"], lambda_pde=constraint["weight"]),
        n_rings=2, n_sectors=3, n_vars=1).loss(torch.ones(2, 6))
    assert constraint["input_shape"] == [2, 6] and constraint["output_shape"] == list(loss.weighted.shape) == []
    assert constraint["parameter_count"] == 0 and "forward" not in constraint
    assert len(result["edges"]) == 2


def test_published_preset_and_saved_pod_definition():
    from dsnnml.domain.algorithm_definition import validate_algorithm_definition

    raw = yaml.safe_load((Path(__file__).parents[2] / "configs/recipes/field_surrogate_staged.yaml").read_text(encoding="utf-8"))
    assert infer_graph_shapes(raw)["valid"]
    raw = graph(designed=True)
    definition = validate_algorithm_definition(dict(schema_version="1.0", component_id="custom:pod-shape",
        component_version="1", display_name="POD", base_component="PODReducer",
        configuration=dict(contract="pod-configuration-v1", n_modes=2, energy_threshold=.99)), require_digest=False)
    raw["nodes"][0]["parameters"] = dict(component_definition=definition)
    result = infer_graph_shapes(raw)
    assert result["valid"] and result["nodes"][0]["call"]["definition_sha256"] == definition["definition_sha256"]
    assert result["edges"][0]["source_shape"] == ["B", 2]


@pytest.mark.parametrize("fault", ["extra_edge", "wrong_port", "duplicate_node", "orphan", "output", "trainable_str", "ports_str", "node_extra",
    "definition_digest", "wrong_field", "wrong_conditions", "row_mismatch", "unknown_input", "rank_conflict", "rank_split", "bad_split", "small_split",
    "unknown_dimension", "unknown_parameter", "decoder_parameter", "bad_constraint", "constraint_vector", "mode", "input_bool", "input_rank", "unknown_dimension_list", "budget"])
def test_rejects_graph_data_and_structure_faults_without_success(fault):
    raw, dims, inputs = graph(designed=fault == "definition_digest", physics=fault in {"bad_constraint", "constraint_vector"}), {}, {}
    if fault == "extra_edge":
        raw["edges"].append(dict(source_node="pod", source_port="coefficients", target_node="network", target_port="conditions"))
    elif fault == "wrong_port":
        raw["edges"][0]["target_port"] = "conditions"
    elif fault == "duplicate_node":
        raw["nodes"].append(copy.deepcopy(raw["nodes"][0]))
    elif fault == "orphan":
        raw["edges"].pop()
    elif fault == "output":
        raw["output_node"] = "network"
    elif fault == "trainable_str":
        raw["nodes"][1]["trainable"] = "false"
    elif fault == "ports_str":
        raw["nodes"][1]["input_ports"] = "conditions"
    elif fault == "node_extra":
        raw["nodes"][0]["component_definition"] = {}
    elif fault == "definition_digest":
        raw["nodes"][1]["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif fault in {"wrong_field", "wrong_conditions", "row_mismatch", "unknown_input", "input_bool", "input_rank"}:
        inputs = {"wrong_field": {"pod.snapshots": [10, 7]}, "wrong_conditions": {"network.conditions": [10, 3]},
            "row_mismatch": {"pod.snapshots": [10, 6], "network.conditions": [11, 2]}, "unknown_input": {"decode.coefficients": [10, 2]},
            "input_bool": {"pod.snapshots": [True, 6]}, "input_rank": {"pod.snapshots": [10, 2, 3]}}[fault]
    elif fault == "rank_conflict":
        dims["pod_modes"] = 3
    elif fault == "rank_split":
        raw["nodes"][0]["parameters"]["n_modes"] = 6
        inputs["pod.snapshots"] = [7, 6]  # Only 4 training rows, not 7 fitting rows.
    elif fault == "bad_split":
        raw["nodes"][1]["parameters"]["train_ratio"] = .9
    elif fault == "small_split":
        inputs["pod.snapshots"] = [4, 6]
    elif fault == "unknown_dimension":
        dims["sequence_length"] = 4
    elif fault == "unknown_dimension_list":
        dims = []
    elif fault == "unknown_parameter":
        raw["nodes"][1]["parameters"]["hidden_width"] = 9
    elif fault == "decoder_parameter":
        raw["nodes"][2]["parameters"]["n_modes"] = 3
    elif fault == "bad_constraint":
        raw["nodes"][3]["parameters"]["target_node"] = "decode"
    elif fault == "constraint_vector":
        raw["nodes"][1]["parameters"].update(n_vars=2, field_variables=["a", "b"])
    elif fault == "mode":
        raw["training_mode"] = "joint"
    else:
        raw["metadata"] = {"padding": "x" * 262144}
    result = infer_graph_shapes(raw, dims, inputs)
    assert not result["valid"] and result["shape_status"] == "unresolved"
    assert result["error_items"][0]["field"] and result["error_items"][0]["description_zh"]
    assert result["parameter_count"] is None and not result["dispatch_authorized"]


def test_order_independence_and_unsupported_graph_are_explicit():
    original = graph()
    reordered = copy.deepcopy(original)
    reordered["nodes"].reverse()
    first, second = infer_graph_shapes(original), infer_graph_shapes(reordered)
    assert first["valid"] and second["valid"] and first["output_shapes"] == second["output_shapes"]
    raw = dict(graph_id="single", name="single", training_mode="staged", output_node="r", nodes=[dict(
        node_id="r", component="RBFLifter", kind="reconstruction", parameters={}, input_ports=["source_mesh", "target_mesh"], output_ports=["lifted_field"])], edges=[])
    result = infer_graph_shapes(raw)
    assert not result["valid"] and result["error_items"]


def test_pure_import_without_numpy_torch_or_files():
    raw = graph(physics=True)
    code = '''
import json, sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'scipy'}:
            raise ModuleNotFoundError('numerical library unavailable: ' + fullname, name=fullname.split('.')[0])
sys.meta_path.insert(0, Block())
from dsnnml.domain.graph_shapes import infer_graph_shapes
r = infer_graph_shapes(json.loads(sys.argv[1]))
assert r['valid'], r
assert not {'numpy','torch','scipy'} & set(sys.modules)
'''
    # The package bootstrap optionally imports torch for old ONNX compatibility;
    # simulate its absence, as the existing single-model pure-import test does.
    run = subprocess.run([sys.executable, "-B", "-c", code, json.dumps(raw)], capture_output=True, timeout=20)
    assert run.returncode == 0, run.stderr.decode(errors="replace")


def test_large_declared_dataset_is_bounded_without_loading_arrays():
    result = infer_graph_shapes(graph(variables=32), input_shapes={"pod.snapshots": [1000000, 192]})
    assert not result["valid"] and result["error_items"][0]["code"] == "SHAPE_ELEMENT_BUDGET"


def test_node_specific_structure_error_maps_back_to_original_graph_position():
    raw = graph()
    raw["nodes"][1]["parameters"]["n_vars"] = 2
    result = infer_graph_shapes(raw)
    assert not result["valid"]
    assert result["error_items"][0]["field"] == "graph.nodes[1].parameters.n_vars"


@pytest.mark.parametrize("filename", ["field_graph_shape_request.json", "field_graph_unknown_shape_request.json"])
def test_examples(filename):
    body = json.loads((Path(__file__).parents[2] / "examples/api_integration" / filename).read_text(encoding="utf-8"))
    assert infer_graph_shapes(body["graph"], body["task_dimensions"], body["input_shapes"])["valid"]
