"""GNN Shape must preserve actual graph branches, rank dependencies and runtime geometry."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.gnn_architecture import gnn_defaults, validate_gnn_definition
from dsnnml.domain.model_shapes import infer_model_shapes

COMPONENT = "GNNTopologyModel"


def parameters(aggregator="sage", designed=False, rings=2, sectors=3):
    arch = dict(hidden_dim=8, n_layers=1, dropout=.2, aggregator=aggregator,
                n_heads=2 if aggregator == "gat" or not designed else 1, attn_leaky_slope=.2)
    params = dict(condition_variables=["a", "b"], field_variables=["p"], n_rings=rings, n_sectors=sectors)
    if designed:
        params["component_definition"] = validate_gnn_definition(dict(schema_version="1.0",
            component_id="custom:shape-gnn", component_version="1", display_name="环面图", base_component=COMPONENT,
            architecture=dict(arch, contract="gnn-annulus-v1")), require_digest=False)
    else:
        params.update(arch)
    return params


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("rings,sectors", [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 4)])
def test_cpu_forward_layers_parameters_edges_and_branch_inputs(aggregator, designed, rings, sectors):
    import torch

    from dsnnml.models.gnn_designed import bind_gnn_definition
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel

    params = parameters(aggregator, designed, rings, sectors)
    arch = (params["component_definition"]["architecture"] if designed
            else {key: params[key] for key in ("hidden_dim", "n_layers", "dropout", "aggregator", "n_heads", "attn_leaky_slope")})
    modes = min(3, rings * sectors)
    config = GNNTopologyConfig(n_rings=rings, n_sectors=sectors, cond_dim=2, n_vars=1, pod_modes=modes,
                              **{key: value for key, value in arch.items() if key != "contract"})
    if designed:
        bind_gnn_definition(config, params["component_definition"])
    model = GNNTopologyModel(config).eval()
    report = infer_model_shapes(COMPONENT, params, {"batch": 2, "pod_modes": modes})
    assert report["valid"] and report["shape_status"] == "exact", report
    observed, captured, handles = [], {}, []
    for path, module in model.named_modules():
        if path and not list(module.children()):
            def hook(module, inputs, output, path=path):
                observed.append((path, type(module).__name__, list(inputs[0].shape), list(output.shape),
                                 sum(p.numel() for p in module.parameters(recurse=False))))
                captured[path] = (inputs[0].detach().clone(), output.detach().clone())
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            output = model(torch.tensor([[1., 2.], [3., 4.]]))
    finally:
        for handle in handles:
            handle.remove()
    expected = [(v["module_path"], v["operation"], v["input_shape"], v["output_shape"], v["parameter_count"])
                for v in report["layers"] if v["operation_kind"] == "module"]
    assert expected == observed
    assert report["output_shapes"] == {"coefficients": list(output.shape)}
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert report["parameter_count"] == sum(v["parameter_count"] for v in report["layers"])
    values = {"input_shapes.input": [2, 2], **{"buffer_shapes." + k: v for k, v in report["buffer_shapes"].items()}}
    state = dict(model.named_parameters())
    for layer in report["layers"]:
        assert layer["input_shape"] == values[layer["input_source"]]
        for key, source in layer["side_input_sources"].items():
            assert layer["side_input_shapes"][key] == values[source]
        for key, shape in layer["parameter_shapes"].items():
            assert shape == list(state[key].shape)
        values[f'layers[{layer["index"]}].output_shape'] = layer["output_shape"]
    for name, shape in report["buffer_shapes"].items():
        assert shape == list(dict(model.named_buffers())[name].shape)
    if aggregator == "gat":
        degrees = (model.nbr_mask == 0).sum(1)
        assert report["topology"]["directed_edge_count"] == int(degrees.sum())
        assert report["topology"]["max_neighbors"] == int(degrees.max())
        split = captured["layers.0.proj"][1].reshape(2, rings * sectors, arch["n_heads"], 8 // arch["n_heads"])
        gathered = split[:, model.nbr_idx]
        scores = (split * model.layers[0].attn_src).sum(-1).unsqueeze(2) + (gathered * model.layers[0].attn_dst).sum(-1)
        assert torch.allclose(scores, captured["layers.0.leaky"][0])
        assert [v for v in report["layers"] if v["operation"] == "GatherNeighbors"][0]["output_shape"] == list(gathered.shape)
    else:
        assert report["topology"]["directed_edge_count"] == int((model.adjacency != 0).sum())
        assert torch.allclose(captured["layers.0.lin_neigh"][0], model.adjacency @ captured["layers.0.lin_self"][0])


@pytest.mark.parametrize("rings,sectors", [(1, 1), (1, 2), (2, 1), (2, 2), (3, 4)])
def test_shared_neighbors_preserve_legacy_adjacency_and_sparse_order(rings, sectors):
    import torch

    from dsnnml.models.gnn_topology import build_annulus_graph, build_neighbor_index

    nodes = rings * sectors
    golden = torch.zeros(nodes, nodes)
    expected = []
    for i in range(rings):
        for j in range(sectors):
            node = i * sectors + j
            neighbors = [node]
            for other in (i * sectors + (j + 1) % sectors, i * sectors + (j - 1) % sectors):
                golden[node, other] = 1.
                if other not in neighbors:
                    neighbors.append(other)
            for ring in (i + 1, i - 1):
                if 0 <= ring < rings:
                    golden[node, ring * sectors + j] = 1.
                    neighbors.append(ring * sectors + j)
            expected.append(neighbors)
    golden /= golden.sum(1, keepdim=True).clamp(min=1.)
    assert torch.equal(build_annulus_graph(rings, sectors).adjacency, golden)
    index, mask = build_neighbor_index(rings, sectors)
    assert [index[i][mask[i] == 0].tolist() for i in range(nodes)] == expected


def test_unbound_rank_is_data_dependent_not_default_twelve_or_zero():
    params = parameters("gat", True)
    original = copy.deepcopy(params)
    report = infer_model_shapes(COMPONENT, params)
    assert report["valid"] and report["shape_status"] == "data_dependent"
    assert report["output_shapes"] == {"coefficients": ["B", "R"]}
    assert report["data_dependencies"]["R"] and report["parameter_count"] is None
    assert report["layers"][-1]["parameter_count"] is None and report["layers"][-1]["shape_status"] == "data_dependent"
    assert all(v["parameter_count"] is not None for v in report["layers"][:-1])
    assert report["buffer_shapes"]["basis"] == [6, "R"]
    assert params == original and report == infer_model_shapes(COMPONENT, params)
    exact_rank = infer_model_shapes(COMPONENT, params, {"pod_modes": 2})
    assert exact_rank["shape_status"] == "symbolic" and exact_rank["parameter_count"] == 226
    assert exact_rank["definition_sha256"] == report["definition_sha256"]
    assert exact_rank["request_sha256"] != report["request_sha256"]


@pytest.mark.parametrize("mutation,dims", [
    ({"condition_variables": []}, {}), ({"condition_variables": ["x", " x"]}, {}),
    ({"condition_variables": ["\ud800"]}, {}), ({"field_variables": []}, {}),
    ({"n_vars": 2}, {}), ({"n_vars": True}, {}), ({"n_rings": 0}, {}),
    ({"n_rings": True}, {}), ({"n_sectors": 1025}, {}), ({"n_rings": 33, "n_sectors": 33}, {}),
    ({"hidden_dim": True}, {}), ({"hidden_dim": 513}, {}), ({"n_layers": 9}, {}),
    ({"dropout": float("nan")}, {}), ({"aggregator": "other"}, {}), ({"n_heads": 0}, {}),
    ({"aggregator": "gat", "n_heads": 3}, {}), ({"attn_leaky_slope": 0}, {}),
    ({"epochs": 1}, {}), ({"pod_modes": 2}, {}), ({"cond_dim": 2}, {}),
    ({}, {"pod_modes": 0}), ({}, {"pod_modes": True}), ({}, {"pod_modes": "2"}),
    ({}, {"pod_modes": 7}), ({}, {"pod_modes": 513}), ({}, {"sequence_length": 3}),
])
def test_bad_parameters_or_dimensions_fail_closed(mutation, dims):
    params = parameters()
    params.update(mutation)
    result = infer_model_shapes(COMPONENT, params, dims)
    assert not result["valid"] and result["shape_status"] == "unresolved" and not result["layers"]
    assert result["parameter_count"] is None and result["error_items"]


def test_custom_authority_and_dependency_boundaries():
    params = parameters(designed=True)
    params["n_heads"] = 8
    assert not infer_model_shapes(COMPONENT, params)["valid"]
    params = parameters(designed=True)
    params["component_definition"]["architecture"]["n_heads"] = 2
    assert not infer_model_shapes(COMPONENT, params)["valid"]
    assert infer_model_shapes(COMPONENT, parameters(), mode="step")["error_items"][0]["field"] == "mode"
    for key, count in (("condition_variables", 257), ("field_variables", 33)):
        params = parameters()
        params[key] = [f"v{i}" for i in range(count)]
        assert not infer_model_shapes(COMPONENT, params)["valid"]


def test_published_example_and_bounded_large_shape_without_allocation():
    path = Path(__file__).resolve().parents[2] / "examples/api_integration/gnn_shape_request.json"
    body = json.loads(path.read_text("utf-8"))
    result = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"])
    assert result["valid"] and result["shape_status"] == "data_dependent"
    assert result["topology"]["directed_edge_count"] == 24 and result["topology"]["max_neighbors"] == 4
    assert infer_model_shapes(COMPONENT, body["parameters"], {"pod_modes": 2})["parameter_count"] == 226
    params = parameters(rings=32, sectors=32)
    params.update(hidden_dim=512, n_layers=8, condition_variables=[f"v{i}" for i in range(256)])
    result = infer_model_shapes(COMPONENT, params, {"batch": 1000000, "pod_modes": 512})
    assert result["valid"] and result["parameter_count"] == 4_856_832 and not result["dispatch_authorized"]


def test_production_snapshot_uses_the_same_structure_defaults(tmp_path):
    from dsnnml.service.gnn_execution import build_graph_native_field_snapshot
    from tests.service.test_gnn_execution import _bindings, _profile, _write_npz

    profile = _profile()
    network = next(n for n in profile.graph.nodes if n.component == COMPONENT)
    for key in gnn_defaults():
        network.parameters.pop(key, None)
    source = _write_npz(tmp_path / "default-field.npz", field_dim=192)
    snapshot = build_graph_native_field_snapshot(profile, _bindings(profile, source))
    for key, value in gnn_defaults().items():
        assert getattr(snapshot, key) == value
    report = infer_model_shapes(COMPONENT, {key: network.parameters[key] for key in ("condition_variables", "field_variables")})
    assert report["valid"] and report["topology"]["node_count"] == 192
    assert report["intermediate_shapes"]["embedded_nodes"] == ["B", 192, snapshot.hidden_dim]
