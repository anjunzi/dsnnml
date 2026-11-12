"""Actual history -> next-field semantics and joint residual ownership."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.graph_shapes import infer_graph_shapes


def request(joint=False, designed=False, rank=2):
    data = dict(point_ids=["a", "b", "c"], field_variables=["p", "t"], sequence_length=3)
    if joint:
        node = dict(node_id="joint", component="JointTemporalField", kind="neural_network", trainable=True,
            input_ports=["training_data"], output_ports=["predictions"],
            parameters=dict(data, n_modes=rank, hidden_dims=[4], decoder_hidden=5, epochs=2))
        raw = dict(graph_id="joint-shape", name="联合下一步场", training_mode="joint", nodes=[node], edges=[], output_node="joint")
        base = "joint.training_data."
    else:
        from tests.service.test_temporal_field_api import recipe

        raw = recipe()
        raw["metadata"]["temporal_data"] = data
        raw["nodes"][0]["parameters"]["n_modes"] = rank
        if designed:
            from dsnnml.domain.algorithm_definition import validate_algorithm_definition
            from dsnnml.domain.lstm_architecture import validate_lstm_definition
            from tests.domain.test_algorithm_definition import draft
            from tests.domain.test_lstm_architecture import draft as lstm_draft

            pod = draft("PODReducer")
            pod["configuration"]["n_modes"] = rank
            network = lstm_draft()
            network["architecture"].update(hidden_dims=[4, 3], dropout=.2)
            raw["nodes"][0]["parameters"] = dict(component_definition=validate_algorithm_definition(pod, require_digest=False))
            raw["nodes"][1]["parameters"] = dict(component_definition=validate_lstm_definition(network, require_digest=False), epochs=2)
        base = "pod.snapshots."
    return dict(graph=raw, task_dimensions=dict(batch=2), input_shapes={base + "times": [40], base + "snapshots": [40, 3, 2]})


def infer(body):
    return infer_graph_shapes(body["graph"], body.get("task_dimensions"), body.get("input_shapes"), mode=body.get("mode", "inference"))


@pytest.mark.parametrize("joint,designed", [(False, False), (False, True), (True, False)])
def test_actual_cpu_layers_next_field_and_joint_branch(joint, designed):
    import numpy as np
    import torch

    from dsnnml.models.joint_temporal import JointTemporalField
    from dsnnml.models.temporal_field import TemporalFieldPredictor
    from dsnnml.training.temporal_field_data import TemporalFieldDataset
    from dsnnml.training.temporal_field_training import prepare_temporal_projection
    from dsnnml.training.temporal_windows import plan_temporal_splits

    body = request(joint, designed)
    original = copy.deepcopy(body)
    report = infer(body)
    assert report["valid"], report
    assert original == body and report["mode"] == "forward"
    rng = np.random.default_rng(91)
    values = rng.normal(size=(40, 3, 2)).astype(np.float32)
    plans = plan_temporal_splits(np.arange(40), sequence_length=3)
    data = TemporalFieldDataset(np.arange(40), values, ("p", "t"), ("a", "b", "c"), plans)
    pod = prepare_temporal_projection(data, n_modes=2).pod
    options = dict(sequence_length=3, hidden_dims=[4, 3] if designed else [4],
                   coefficient_mean=[1., -2.], coefficient_scale=[.4, 2.], dropout=.2 if designed else 0.)
    model = (JointTemporalField(pod, **options, decoder_hidden=5, field_scale=[1., 2., 3., 4., 5., 6.])
             if joint else TemporalFieldPredictor(pod, **options)).eval()
    if joint:
        with torch.no_grad():
            model.residual_decoder[2].weight.fill_(.03)
            model.residual_decoder[2].bias.fill_(.07)
    observed, hooks = [], []
    for path, module in model.named_modules():
        if path and not list(module.children()) and not path.startswith("pod"):
            def record(module, args, output, path=path):
                value = output[0] if isinstance(output, tuple) else output
                observed.append((path, list(args[0].shape), list(value.shape)))
            hooks.append(module.register_forward_hook(record))
    x = torch.from_numpy(values[:6].reshape(2, -1))
    output = model(x)
    for hook in hooks:
        hook.remove()
    lstm = report["nodes"][0]["internal_calls"]["network"] if joint else report["nodes"][1]["call"]
    expected = [("network." + layer["module_path"], layer["input_shape"], layer["output_shape"]) for layer in lstm["layers"] if layer["operation_kind"] == "module"]
    if joint:
        residual = report["nodes"][0]["internal_calls"]["residual_path"]
        expected += [(layer["module_path"], layer["input_shape"], layer["output_shape"]) for layer in residual["layers"] if layer["operation_kind"] == "module"]
        assert residual["parameter_count"] == sum(p.numel() for p in model.residual_decoder.parameters())
    assert expected == observed
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert report["input_shapes"] == {"history": list(x.shape)}
    assert report["output_shapes"] == {"next_field": list(output.shape)} == {"next_field": [2, 6]}
    physical = x.reshape(2, 3, 6)
    history = pod.encode(physical)
    sequence = model.network(history)
    selected = sequence[:, -1, :]
    base = pod.decode(selected)
    if joint:
        normalized = (selected - model.network.output_mean) / model.network.output_std
        expected_output = base + model.residual_decoder(normalized) * model.field_scale
        assert not torch.allclose(base, output)
        assert residual["buffer_shapes"]["field_scale"] == list(model.field_scale.shape)
    else:
        expected_output = base
    torch.testing.assert_close(output, expected_output)
    assert [(a["input_shape"], a["output_shape"]) for a in report["adapters"]] == [
        (list(x.shape), list(physical.shape)), (list(sequence.shape), list(selected.shape))]
    assert report["split_sizes"] == {k: v.stop - v.start for k, v in plans.items()}
    assert report["window_counts"] == {k: len(v) for k, v in plans.items()} == dict(train=25, validation=3, test=3)
    assert len(report["edges"]) == (0 if joint else 2)


@pytest.mark.parametrize("joint,designed", [(False, False), (False, True), (True, False)])
def test_unknown_rank_and_rows_are_not_upper_bound_estimates(joint, designed):
    body = request(joint, designed, None)
    body["input_shapes"], body["task_dimensions"] = {}, {}
    result = infer(body)
    assert result["valid"] and result["shape_status"] == "data_dependent", result
    assert result["parameter_count"] is None and result["split_sizes"] == result["window_counts"] == {}
    assert result["output_shapes"] == {"next_field": ["B", 6]}
    calls = result["nodes"][0]["internal_calls"] if joint else {"network": result["nodes"][1]["call"]}
    layers = calls["network"]["layers"]
    assert next(layer for layer in layers if layer["operation"] == "LSTM")["parameter_count"] is None
    assert next(layer for layer in layers if layer["operation"] == "Linear")["parameter_count"] is None
    if joint:
        assert calls["residual_path"]["parameter_count"] is None
        linear = [layer for layer in calls["residual_path"]["layers"] if layer["operation"] == "Linear"]
        assert linear[0]["parameter_count"] is None and linear[1]["parameter_count"] == 36


@pytest.mark.parametrize("fault", ["shape2d", "rows", "axis", "times2d", "step", "rank", "centered_rank", "window", "extra", "bool", "joint_budget"])
def test_reject_conflicts_without_implicit_reshape(fault):
    body = request(joint=fault == "joint_budget")
    shapes = body["input_shapes"]
    if fault == "shape2d":
        shapes["pod.snapshots.snapshots"] = [40, 6]
    elif fault == "rows":
        shapes["pod.snapshots.times"] = [41]
    elif fault == "axis":
        shapes["pod.snapshots.snapshots"] = [40, 2, 3]
    elif fault == "times2d":
        shapes["pod.snapshots.times"] = [40, 1]
    elif fault == "step":
        body["mode"] = "step"
    elif fault == "rank":
        body["task_dimensions"]["pod_modes"] = 3
    elif fault == "centered_rank":
        body["graph"]["metadata"]["temporal_data"].update(sequence_length=1, point_ids=[str(i) for i in range(10)])
        body["graph"]["nodes"][0]["parameters"]["n_modes"] = 14
        body["input_shapes"] = {"pod.snapshots.times": [20]}
    elif fault == "window":
        body["graph"]["metadata"]["temporal_data"]["sequence_length"] = 6
    elif fault == "extra":
        shapes["pod.snapshots.other"] = [40]
    elif fault == "bool":
        shapes["pod.snapshots.times"] = [True]
    elif fault == "joint_budget":
        p = body["graph"]["nodes"][0]["parameters"]
        p.update(point_ids=[str(i) for i in range(8000)], field_variables=["p", "t"], decoder_hidden=256)
        body["input_shapes"] = {}
    report = infer(body)
    assert not report["valid"] and report["error_items"] and report["parameter_count"] is None, report
    if fault == "centered_rank":
        assert "中心化" in report["error_items"][0]["description_zh"]


def test_model_order_is_not_execution_order():
    body = request()
    first = infer(body)
    body["graph"]["nodes"].reverse()
    second = infer(body)
    assert first["valid"] and second["valid"]
    assert first["output_shapes"] == second["output_shapes"] and first["parameter_count"] == second["parameter_count"]


@pytest.mark.parametrize("name,parameters", [
    ("temporal_graph_shape_request.json", 138),
    ("temporal_graph_unknown_shape_request.json", None),
    ("joint_temporal_shape_request.json", 189),
])
def test_published_examples(name, parameters):
    body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
    report = infer(body)
    assert report["valid"], report
    assert report["parameter_count"] == parameters
    assert report["output_shapes"] == {"next_field": ["B" if parameters is None else 2, 6]}


@pytest.mark.parametrize("joint,designed", [(False, False), (False, True), (True, False)])
def test_no_numeric_imports_or_data_access(joint, designed):
    script = '''
import builtins,json,sys
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'numpy','torch','scipy'}:
        raise ModuleNotFoundError(name=name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from dsnnml.domain.graph_shapes import infer_graph_shapes
body=json.loads(sys.argv[1])
report=infer_graph_shapes(body['graph'],body['task_dimensions'],body['input_shapes'])
assert report['valid'],report
assert not {'numpy','torch','scipy'} & set(sys.modules)
'''
    proc = subprocess.run([sys.executable, "-B", "-c", script, json.dumps(request(joint, designed))], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
