"""Frozen backbone ownership, physical wrappers and last-time-step truth."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.graph_shapes import infer_graph_shapes


def request(spatial_dimension=None, pool="avg"):
    from dsnnml.domain.cnn_architecture import validate_cnn_definition
    from tests.domain.test_cnn_architecture import draft

    dim = spatial_dimension or 2
    axes = {1: dict(grid_length=5), 2: dict(grid_height=3, grid_width=4), 3: dict(grid_depth=2, grid_height=3, grid_width=4)}[dim]
    structure = dict(input_variables=["temperature", "pressure"], output_variables=["old_a", "old_b", "old_c"], **axes)
    if spatial_dimension is None:
        structure.update(channels=[4, 6], kernel_size=3)
    else:
        definition = draft()
        definition["architecture"].update(spatial_dimension=dim, global_pool=pool)
        structure["component_definition"] = validate_cnn_definition(definition, require_digest=False)
    data = dict(input_variables=structure["input_variables"], target_variables=["next_a", "next_b"],
                spatial_dimension=dim, sequence_length=2, sample_period_seconds=.1, **axes)
    graph = dict(graph_id="frozen-cnn-shape", name="Frozen CNN sequence", training_mode="staged", output_node="lstm",
        metadata={"cnn_temporal_data": data}, nodes=[
            dict(node_id="cnn", component="CNNFieldEncoder", kind="neural_network", trainable=False,
                 input_ports=["training_data"], output_ports=["features"],
                 parameters=dict(source_job_id="source-cnn", expected_source_identity="a" * 64)),
            dict(node_id="lstm", component="LSTMBlackbox", kind="neural_network", trainable=True,
                 input_ports=["features"], output_ports=["predictions"], parameters=dict(hidden_dims=[4, 3], dropout=.2, epochs=2))],
        edges=[dict(source_node="cnn", source_port="features", target_node="lstm", target_port="features")])
    return dict(graph=graph, task_dimensions=dict(batch=3), input_shapes={"cnn.training_data.times": [18]},
                source_models={"cnn": dict(source_job_id="source-cnn", source_identity="a" * 64, structure=structure)})


def infer(body):
    return infer_graph_shapes(body["graph"], body.get("task_dimensions"), body.get("input_shapes"),
                              mode=body.get("mode", "inference"), source_models=body.get("source_models"))


@pytest.mark.parametrize("dim,pool", [(None, "avg"), (1, "avg"), (2, "avg"), (3, "avg"), (1, "max"), (2, "max"), (3, "max")])
def test_real_layers_physical_output_and_frozen_parameter_ownership(dim, pool):
    import torch

    from dsnnml.domain.cnn_geometry import spatial_shape
    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.models.cnn_features import FrozenCNNFeatures
    from dsnnml.models.cnn_temporal import FrozenCNNLSTM

    body = request(dim, pool)
    original = copy.deepcopy(body)
    report = infer(body)
    assert report["valid"], report
    assert original == body
    params = body["source_models"]["cnn"]["structure"]
    source = build_cnn_model(params)
    encoder = FrozenCNNFeatures(source, torch.tensor([20., 100.]), torch.tensor([2., 10.]), grid_shape=spatial_shape(params))
    model = FrozenCNNLSTM(encoder, 2, torch.tensor([7., 8.]), torch.tensor([.2, .4]), hidden_dims=[4, 3], dropout=.2).eval()
    observed, hooks = [], []
    for path, module in model.named_modules():
        if path and not list(module.children()):
            def record(module, args, output, path=path):
                value = output[0] if isinstance(output, tuple) else output
                observed.append((path, list(args[0].shape), list(value.shape)))
            hooks.append(module.register_forward_hook(record))
    history = torch.randn(3, model.input_width)
    result = model(history)
    for hook in hooks:
        hook.remove()
    expected = [(prefix + layer["module_path"], layer["input_shape"], layer["output_shape"])
                for node, prefix in zip(report["nodes"], ("encoder.", "network."))
                for layer in node["call"]["layers"] if layer["operation_kind"] == "module"]
    assert expected == observed
    assert report["input_shapes"] == {"grid_history": list(history.shape)}
    assert report["output_shapes"] == {"next_targets": list(result.shape)} == {"next_targets": [3, 2]}
    features = model.encoder(history.reshape(-1, encoder.flat_width)).reshape(3, 2, 6)
    sequence = model.network(features)
    torch.testing.assert_close(sequence[:, -1, :], result)
    counts = dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                  total=sum(p.numel() for p in model.parameters()))
    assert report["parameter_counts"] == counts
    assert report["parameter_count"] == counts["trainable"]
    assert report["nodes"][0]["call"]["parameter_count"] == counts["frozen"]
    assert sum(p.numel() for p in source.parameters()) > counts["frozen"]
    assert not any((layer["module_path"] or "").startswith("head") for layer in report["nodes"][0]["call"]["layers"])
    assert report["window_counts"] == report["split_sizes"] == {}
    assert report["source_bindings"]["cnn"]["weights_verified"] is False
    frozen = copy.deepcopy(model.encoder.state_dict())
    model.train()
    features.requires_grad_(True)
    model.forward_features(features).sum().backward()
    assert features.grad is None and all(p.grad is None for p in model.encoder.parameters())
    assert all(not module.training for module in model.encoder.modules())
    assert all(torch.equal(v, model.encoder.state_dict()[k]) for k, v in frozen.items())


@pytest.mark.parametrize("dim", [None, 1, 2, 3])
def test_symbolic_batch_unknown_rows_and_renamed_nodes(dim):
    body = request(dim)
    body["task_dimensions"] = body["input_shapes"] = {}
    graph = body["graph"]
    graph["nodes"][0]["node_id"] = "encoder"
    graph["edges"][0]["source_node"] = "encoder"
    body["source_models"]["encoder"] = body["source_models"].pop("cnn")
    graph["nodes"].reverse()
    report = infer(body)
    assert report["valid"] and report["shape_status"] == "symbolic", report
    assert report["nodes"][0]["call"]["output_shapes"] == {"features": ["B*2", 6]}
    assert report["output_shapes"] == {"next_targets": ["B", 2]}
    assert report["data_shapes"]["encoder.training_data.times"] == ["N"]
    assert report["edges"][0]["source_shape"] == ["B*2", 6]
    assert report["edges"][0]["target_shape"] == ["B", 2, 6]


@pytest.mark.parametrize("fault", ["missing", "pin", "job", "extra_source", "extra_field", "defaults", "variables", "grid", "dtype",
    "window_axis", "rows", "few_rows", "frames", "extra_array", "step", "pod_modes", "trainable", "saved_lstm", "budget"])
def test_reject_without_guessing_source_or_new_graph(fault):
    body = request()
    source = body["source_models"]["cnn"]
    if fault == "missing":
        body.pop("source_models")
    elif fault in {"pin", "job"}:
        source["source_identity" if fault == "pin" else "source_job_id"] = "other"
    elif fault == "extra_source":
        body["source_models"]["lstm"] = source
    elif fault == "extra_field":
        source["weights_verified"] = True
    elif fault == "defaults":
        source["structure"].pop("channels")
    elif fault == "variables":
        source["structure"]["input_variables"].reverse()
        body["graph"]["metadata"]["cnn_temporal_data"]["input_variables"] = ["temperature", "pressure"]
    elif fault == "grid":
        source["structure"]["grid_width"] = 5
    elif fault == "dtype":
        body["input_shapes"]["cnn.training_data.times"] = [True]
    elif fault == "window_axis":
        body["input_shapes"]["cnn.training_data.grids"] = [18, 2, 2, 3, 4]
    elif fault == "rows":
        body["input_shapes"]["cnn.training_data.targets"] = [19, 2]
    elif fault in {"few_rows", "frames"}:
        body["input_shapes"]["cnn.training_data.times"] = [8 if fault == "few_rows" else 100001]
    elif fault == "extra_array":
        body["input_shapes"]["cnn.training_data.images"] = [18]
    elif fault == "step":
        body["mode"] = "step"
    elif fault == "pod_modes":
        body["task_dimensions"]["pod_modes"] = 2
    elif fault == "trainable":
        body["graph"]["nodes"][0]["trainable"] = True
    elif fault == "saved_lstm":
        body["graph"]["nodes"][1]["parameters"]["component_definition"] = {}
    else:
        source["structure"]["grid_width"] = 200000
        body["graph"]["metadata"]["cnn_temporal_data"]["grid_width"] = 200000
    report = infer(body)
    assert not report["valid"] and report["error_items"] and report["parameter_count"] is None, report


def test_no_numeric_modules_or_source_reads():
    script = '''
import builtins,json,sys
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'numpy','torch','scipy'}:
        raise ModuleNotFoundError(name=name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from dsnnml.domain.graph_shapes import infer_graph_shapes
b=json.loads(sys.argv[1])
r=infer_graph_shapes(b['graph'],b['task_dimensions'],b['input_shapes'],source_models=b['source_models'])
assert r['valid'],r
assert not {'numpy','torch','scipy'} & set(sys.modules)
'''
    proc = subprocess.run([sys.executable, "-B", "-c", script, json.dumps(request(3))], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("name,frozen", [("cnn_temporal_shape_request.json", 318),
    ("cnn_temporal_1d_shape_request.json", 66), ("cnn_temporal_3d_shape_request.json", 258)])
def test_published_examples(name, frozen):
    body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
    report = infer(body)
    assert report["valid"], report
    assert report["parameter_counts"] == dict(trainable=308, frozen=frozen, total=308 + frozen)
    assert report["output_shapes"] == {"next_targets": [3, 2]}
