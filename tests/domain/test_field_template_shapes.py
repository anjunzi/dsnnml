"""Fixed-template internal calls versus real CPU model returns and adapters."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.graph_shapes import infer_graph_shapes


def request(variables=2, rank=2, rows=20):
    node = dict(node_id="surrogate", component="FieldSurrogate", kind="neural_network", trainable=True,
        input_ports=["training_data"], output_ports=["dense_field"],
        parameters=dict(hidden_dims=[4, 3], n_modes=rank, seq_len=2, dropout=.1, epochs=2))
    graph = dict(graph_id="field-template-shape", name="固定时序场", nodes=[node], edges=[], output_node="surrogate", training_mode="staged")
    arrays = dict(conditions=[rows, 2], coarse_fields=[rows, 4 * variables], dense_fields=[rows, 9 * variables],
                  coarse_coords=[4, 2], dense_coords=[9, 2])
    return dict(graph=graph, task_dimensions=dict(batch=2), input_shapes={"surrogate.training_data." + k: v for k, v in arrays.items()})


def infer(body):
    return infer_graph_shapes(body["graph"], body.get("task_dimensions"), body["input_shapes"], mode=body.get("mode", "inference"))


@pytest.mark.parametrize("variables", [1, 2])
@pytest.mark.parametrize("mode", ["inference", "forward", "reconstruct", "reconstruct_channels", "step"])
def test_real_calls_and_spatial_adapters(variables, mode, monkeypatch):
    import torch

    from dsnnml.models.field_surrogate import FieldSurrogate
    from dsnnml.models.reduction import RBFLifter
    from tests.models.test_field_surrogate import _grid

    body = request(variables)
    body["mode"] = mode
    batch = 1 if mode == "step" else 2
    body["task_dimensions"]["batch"] = batch
    original = copy.deepcopy(body)
    report = infer(body)
    assert report["valid"], report
    assert body == original and not report["dispatch_authorized"]
    assert report["mode"] == ("reconstruct" if mode == "inference" else mode)
    generator = torch.Generator().manual_seed(31)
    original_fit, fit_samples = RBFLifter.fit, []
    def record_fit(*args, **kwargs):
        fit_samples.append(list(kwargs["samples"].shape))
        return original_fit(*args, **kwargs)
    monkeypatch.setattr(RBFLifter, "fit", record_fit)
    model, _ = FieldSurrogate.assemble(torch.randn(14, 4 * variables, generator=generator), _grid(2), _grid(3),
        cond_dim=2, n_vars=variables, n_modes=2, hidden_dims=[4, 3], seq_len=2, dropout=.1)
    model.eval()
    # Nontrivial normalization is part of the actual LSTM, not an extra graph edge.
    model.lstm.input_mean.fill_(.5)
    model.lstm.output_mean.fill_(2.)
    calls, observed = report["nodes"][0]["internal_calls"], []
    handles = []
    for path, module in model.lstm.named_modules():
        if path and not list(module.children()):
            def hook(module, args, output, path=path):
                actual = output[0] if isinstance(output, tuple) else output
                observed.append((path, list(args[0].shape), list(actual.shape)))
            handles.append(module.register_forward_hook(hook))
    x = torch.randn(batch, 2, generator=generator) if mode == "step" else torch.randn(batch, 2, 2, generator=generator)
    if mode == "step":
        output, state = model.step(x, model.init_inference_state(torch.device("cpu")))
        for i, value in enumerate(state.h):
            assert report["output_shapes"][f"state.h[{i}]"] == list(value.shape)
            assert report["output_shapes"][f"state.c[{i}]"] == list(state.c[i].shape)
        assert report["output_shapes"]["state.kv_cache"] == list(state.kv_cache.shape)
    else:
        output = getattr(model, "reconstruct" if mode == "inference" else mode)(x)
    for handle in handles:
        handle.remove()
    assert fit_samples == [[14 * variables, 4]]
    key = "coefficients" if mode == "forward" else "dense_field"
    assert report["output_shapes"][key] == list(output.shape)
    assert report["input_shapes"]["conditions"] == list(x.shape)
    expected = [(layer["module_path"], layer["input_shape"], layer["output_shape"])
                for layer in calls["lstm"]["layers"] if layer["operation_kind"] == "module"]
    assert expected == observed
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert report["nodes"][0]["call"] is None and report["edges"] == []
    assert report["split_sizes"] == dict(train=14, validation=3, test=3)
    assert report["window_counts"] == dict(train=13, validation=2, test=2)
    assert calls["pod.encode_training_target"]["output_shapes"]["coefficients"][-1] == model.config.pod_modes
    if mode != "forward":
        assert calls["rbf"]["buffer_shapes"]["lift_operator"] == list(model.rbf.lift_operator.shape)
        assert calls["pod.decode"]["buffer_shapes"]["basis"] == list(model.pod.basis.shape)
    expected_adapters = (2 if variables > 1 and mode != "forward" else 0) + int(mode == "reconstruct_channels")
    assert len(report["adapters"]) == expected_adapters
    if mode != "forward":
        coefficients = model.lstm.step(x, model.init_inference_state(torch.device("cpu")))[0] if mode == "step" else model.lstm(x)
        coarse_values = model.pod.decode(coefficients)
        lead = list(coarse_values.shape[:-1])
        if variables > 1:
            channel_values = coarse_values.reshape(*lead, 4, variables)
            lifted = model.rbf.lift_channels(channel_values)
            flat = lifted.reshape(*lead, 9 * variables)
            observed_adapters = [(list(coarse_values.shape), list(channel_values.shape)), (list(lifted.shape), list(flat.shape))]
        else:
            flat, observed_adapters = model.rbf.lift(coarse_values), []
        expected_output = flat.reshape(*lead, 9, variables) if mode == "reconstruct_channels" else flat
        if mode == "reconstruct_channels":
            observed_adapters.append((list(flat.shape), list(expected_output.shape)))
        torch.testing.assert_close(output, expected_output)
        assert [(a["input_shape"], a["output_shape"]) for a in report["adapters"]] == observed_adapters


def test_unknown_rank_rows_and_runtime_defaults():
    body = request(rank=None, rows="N")
    body["graph"]["nodes"][0]["parameters"] = {}
    body["task_dimensions"] = {}
    report = infer(body)
    assert report["valid"] and report["shape_status"] == "data_dependent", report
    assert report["parameter_count"] is None and report["split_sizes"] == report["window_counts"] == {}
    assert report["output_shapes"]["dense_field"] == ["B", 16, 18]
    network = report["nodes"][0]["internal_calls"]["lstm"]
    layers = [layer for layer in network["layers"] if layer["operation"] == "LSTM"]
    assert [layer["output_shape"][-1] for layer in layers] == [64, 32]
    assert all(layer["parameter_count"] is not None for layer in layers)
    assert network["layers"][-2]["parameter_count"] is None
    assert network["output_shapes"]["predictions"] == ["B", 16, "R"]


def test_shared_window_rules_and_one_sided_rows():
    from dsnnml.domain.field_geometry import field_sequence_plans
    from dsnnml.training.field_candidate_identity import _plans

    for rows in (20, 40, 99):
        for stride in (1, 2, 8):
            assert field_sequence_plans(rows, 2, stride) == _plans(rows, 2, stride)
    body = request(rows="N")
    body["input_shapes"]["surrogate.training_data.conditions"][0] = 20
    result = infer(body)
    assert result["valid"] and result["split_sizes"]["train"] == 14
    assert all(v[0] == 20 for k, v in result["data_shapes"].items() if not k.endswith("coords"))


@pytest.mark.parametrize("fault", ["missing", "rows", "channels", "coords", "rank", "large", "mode", "step_batch",
    "ports", "joint", "definition", "typo", "bool", "window", "hidden", "nan", "data3d", "unknown_width"])
def test_bad_declarations_are_not_empty_success(fault):
    body = request()
    params, data = body["graph"]["nodes"][0]["parameters"], body["input_shapes"]
    if fault == "missing":
        data.pop("surrogate.training_data.conditions")
    elif fault == "rows":
        data["surrogate.training_data.coarse_fields"][0] = 22
    elif fault == "channels":
        data["surrogate.training_data.dense_fields"][1] = 17
    elif fault == "coords":
        data["surrogate.training_data.coarse_coords"][1] = 1
    elif fault == "rank":
        body["task_dimensions"]["pod_modes"] = 3
    elif fault == "large":
        data["surrogate.training_data.conditions"][1] = 1_000_000
    elif fault == "mode":
        body["mode"] = "decode"
    elif fault == "step_batch":
        body["mode"] = "step"
    elif fault == "ports":
        body["graph"]["nodes"][0]["output_ports"] = ["other"]
    elif fault == "joint":
        body["graph"]["training_mode"] = "joint"
    elif fault == "definition":
        params["component_definition"] = {}
    elif fault == "typo":
        params["hidden_dim"] = 4
    elif fault == "bool":
        data["surrogate.training_data.conditions"][1] = True
    elif fault == "window":
        params["seq_len"] = 4
    elif fault == "hidden":
        params["hidden_dims"] = [1024] * 8
    elif fault == "nan":
        params["dropout"] = float("nan")
    elif fault == "data3d":
        data["surrogate.training_data.coarse_fields"] = [20, 4, 2]
    elif fault == "unknown_width":
        data["surrogate.training_data.conditions"][1] = "D"
    result = infer(body)
    assert not result["valid"] and result["error_items"], result
    assert result["parameter_count"] is None and result["nodes"] == []


def test_no_numeric_dependency_or_runtime_import():
    body = request()
    script = '''
import builtins,json,sys
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'torch','numpy','scipy'}:
        raise ModuleNotFoundError(name=name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from dsnnml.domain.graph_shapes import infer_graph_shapes
body=json.loads(sys.argv[1])
report=infer_graph_shapes(body['graph'],body['task_dimensions'],body['input_shapes'])
assert report['valid'],report
assert not {'torch','numpy','scipy'} & set(sys.modules)
'''
    result = subprocess.run([sys.executable, "-B", "-c", script, json.dumps(body)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("filename", ["field_template_shape_request.json", "field_template_unknown_shape_request.json"])
def test_published_request(filename):
    body = json.loads((Path(__file__).resolve().parents[2] / "examples" / "api_integration" / filename).read_text(encoding="utf-8"))
    result = infer(body)
    assert result["valid"], result
    if "unknown" in filename:
        assert result["output_shapes"]["dense_field"] == ["B", 2, 9, 2] and result["parameter_count"] is None
    else:
        assert result["output_shapes"]["dense_field"] == [2, 2, 18] and result["parameter_count"] == 244
