"""Transformer static explanations must reflect real residuals and parameter ownership."""

import copy
import json
import re
from pathlib import Path

import pytest

from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.transformer_architecture import validate_transformer_definition

COMPONENT = "TransformerAnomalyDetector"


def parameters(designed=False, structure=None):
    arch = dict(d_model=8, n_heads=2, n_layers=1, ffn_dim=16, max_len=16, dropout=.1)
    arch.update(structure or {})
    params = {"sensor_variables": ["p", "t"]}
    if designed:
        params["component_definition"] = validate_transformer_definition({
            "schema_version": "1.0", "component_id": "custom:shape-transformer", "component_version": "1",
            "display_name": "整窗重构结构", "base_component": COMPONENT,
            "architecture": dict(arch, contract="transformer-reconstruction-v1")}, require_digest=False)
    else:
        params.update({key: value for key, value in arch.items() if key != "max_len"})
        params["seq_len"] = arch["max_len"]
    return params


@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("structure", [{}, {"d_model": 3, "n_heads": 1, "ffn_dim": 5, "n_layers": 2},
                                      {"d_model": 2, "n_heads": 2, "n_layers": 8, "ffn_dim": 3}])
@pytest.mark.parametrize("training", [False, True])
def test_cpu_modules_residuals_parameters_and_fused_output(designed, structure, training):
    import torch

    from dsnnml.models.transformer_anomaly import (
        TransformerAnomalyConfig,
        TransformerAnomalyDetector,
    )

    params = parameters(designed, structure)
    if not designed:
        params["seq_len"] = 3
    arch = (params["component_definition"]["architecture"] if designed
            else dict({k: v for k, v in params.items() if k not in {"sensor_variables", "seq_len"}}, max_len=params["seq_len"]))
    config = {k: v for k, v in arch.items() if k != "contract"}
    model = TransformerAnomalyDetector(TransformerAnomalyConfig(n_sensors=2, **config))
    model.train(training)
    report = infer_model_shapes(COMPONENT, params, {"batch": 2, "sequence_length": 3})
    assert report["valid"] and report["shape_status"] == "exact", report
    observed, tensors, handles = [], {}, []
    for path, module in model.named_modules():
        if path and (isinstance(module, torch.nn.MultiheadAttention) or not list(module.children())):
            def hook(module, inputs, output, path=path):
                tensor = output[0] if isinstance(module, torch.nn.MultiheadAttention) else output
                observed.append((path, type(module).__name__, list(inputs[0].shape), list(tensor.shape),
                                 sum(p.numel() for p in module.parameters())))
                tensors[path] = (inputs[0].detach().clone(), tensor.detach().clone())
            handles.append(module.register_forward_hook(hook))
    previous = torch.backends.mha.get_fastpath_enabled()
    x = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2) / 12
    try:
        # Instrument the non-fused equivalent without changing production builders.
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            actual = model(x)
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)
        for handle in handles:
            handle.remove()
    expected = [(v["module_path"], v["operation"], v["input_shape"], v["output_shape"], v["parameter_count"])
                for v in report["layers"] if v["operation_kind"] == "module"]
    assert expected == observed
    assert report["output_shapes"] == {"reconstruction": list(actual.shape)}
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert report["parameter_count"] == sum(v["parameter_count"] for v in report["layers"])
    assert len(report["layers"]) == 3 + arch["n_layers"] * 11
    state = dict(model.named_parameters())
    for layer in report["layers"]:
        for path, shape in layer["parameter_shapes"].items():
            assert shape == list(state[path].shape)
        if layer["operation"] == "ResidualAdd":
            source = int(re.fullmatch(r"layers\[(\d+)\]\.output_shape", layer["side_input_sources"]["residual"])[1])
            assert source < layer["index"]
            assert layer["side_input_shapes"]["residual"] == report["layers"][source]["output_shape"]
            assert layer["module_path"] is None
        if layer["operation"] == "MultiheadAttention":
            assert layer["logical_shapes"]["attention_scores"] == [2, arch["n_heads"], 3, 3]
            assert layer["logical_shapes"]["query_heads"] == [2, arch["n_heads"], 3, arch["d_model"] // arch["n_heads"]]
            assert sum(state[p].numel() for p in layer["parameter_shapes"]) == layer["parameter_count"]
    for i in range(arch["n_layers"]):
        root = f"encoder.layers.{i}"
        assert torch.allclose(tensors[root + ".norm2"][0],
                              tensors[root + ".norm1"][0] + tensors[root + ".dropout1"][1])
        next_path = f"encoder.layers.{i + 1}.norm1" if i + 1 < arch["n_layers"] else "output_proj"
        assert torch.allclose(tensors[next_path][0], tensors[root + ".norm2"][0] + tensors[root + ".dropout2"][1])
        assert torch.allclose(tensors[root + ".dropout"][0], torch.nn.functional.gelu(tensors[root + ".linear1"][1]))
    assert not any(v["module_path"] and v["module_path"].endswith(".out_proj") for v in report["layers"])
    if not training:
        with torch.no_grad():
            # Float32 fused/unfused rounding can amplify through width-2 LayerNorm.
            # Keep the actual float32 structure checks above; compare mathematical
            # paths on a high-precision copy, not an arbitrary float32 tolerance.
            normal = model(x)
            assert normal.shape == actual.shape and normal.dtype == actual.dtype
            reference = copy.deepcopy(model).double()
            try:
                torch.backends.mha.set_fastpath_enabled(False)
                slow = reference(x.double())
                torch.backends.mha.set_fastpath_enabled(True)
                fast = reference(x.double())
                torch.testing.assert_close(fast, slow, atol=1e-9, rtol=1e-7)
            finally:
                torch.backends.mha.set_fastpath_enabled(previous)


def test_fused_reference_is_stable_for_narrow_deep_seed():
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        test_cpu_modules_residuals_parameters_and_fused_output(
            False, {"d_model": 2, "n_heads": 2, "n_layers": 8, "ffn_dim": 3}, False)


def test_symbolic_dimensions_identity_defaults_and_published_example():
    params = parameters(True)
    original = copy.deepcopy(params)
    report = infer_model_shapes(COMPONENT, params)
    assert report["valid"] and report["input_shapes"]["input"] == ["B", "T", 2]
    assert report["output_shapes"] == {"reconstruction": ["B", "T", 2]}
    assert report["definition_sha256"] == params["component_definition"]["definition_sha256"]
    assert "2≤T≤16" in report["symbols"]["T"]
    assert report == infer_model_shapes(COMPONENT, params) and params == original
    params["seq_len"] = 3
    assert infer_model_shapes(COMPONENT, params)["input_shapes"]["input"] == ["B", 3, 2]
    path = Path(__file__).resolve().parents[2] / "examples/api_integration/transformer_shape_request.json"
    body = json.loads(path.read_text("utf-8"))
    example = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
    assert example["valid"] and example["parameter_count"] == 690 and len(example["layers"]) == 14
    default = infer_model_shapes(COMPONENT, {"sensor_variables": ["x"]})
    assert default["valid"] and default["layers"][0]["output_shape"] == ["B", "T", 32]
    assert default["parameter_count"] is None and default["layers"][1]["parameter_count"] is None
    assert default["layers"][1]["parameter_shapes"] == {"pos_enc.learnable": ["T", 32]}
    assert len(default["layers"]) == 25 and "2≤T≤2048" in default["symbols"]["T"]


@pytest.mark.parametrize("mutations,dims", [
    ({"sensor_variables": []}, {}), ({"sensor_variables": ["p", " p"]}, {}),
    ({"sensor_variables": ["\ud800"]}, {}), ({"sensor_variables": ["x"] * 4097}, {}),
    ({"d_model": True}, {}), ({"d_model": 7}, {}), ({"n_heads": 0}, {}),
    ({"n_layers": 9}, {}), ({"ffn_dim": 2049}, {}), ({"max_len": 4097}, {}),
    ({"dropout": float("nan")}, {}), ({"dropout": .9}, {}), ({"dropout": True}, {}),
    ({"seq_len": None}, {}), ({"seq_len": True}, {}), ({"seq_len": 1}, {}),
    ({"seq_len": 4097}, {}), ({"seq_len": 4}, {"sequence_length": 3}),
    ({}, {"sequence_length": 1}), ({}, {"sequence_length": True}), ({}, {"sequence_length": "3"}),
    ({}, {"sequence_length": 17}), ({}, {"spatial_shape": [3]}),
    ({"threshold": .5}, {}), ({"epochs": 1}, {}), ({"n_sensors": 2}, {}),
    ({"input_variables": ["x"]}, {}), ({"causal": True}, {}),
])
def test_invalid_inputs_do_not_become_success(mutations, dims):
    params = parameters()
    params.update(mutations)
    result = infer_model_shapes(COMPONENT, params, dims)
    assert not result["valid"] and result["shape_status"] == "unresolved"
    assert result["parameter_count"] is None and result["layers"] == [] and result["error_items"]


def test_custom_conflicts_tampering_and_no_step():
    for key, value in (("d_model", 8), ("dropout", .1), ("max_len", 16)):
        params = parameters(True)
        params[key] = value
        assert not infer_model_shapes(COMPONENT, params)["valid"]
    params = parameters(True)
    params["component_definition"]["architecture"]["dropout"] = .2
    assert not infer_model_shapes(COMPONENT, params)["valid"]
    assert infer_model_shapes(COMPONENT, parameters(), mode="step")["error_items"][0]["field"] == "mode"


def test_attention_and_parameter_budgets_are_static_and_symbolic_is_not_admission():
    params = parameters(structure={"d_model": 16, "n_heads": 16, "max_len": 4096})
    params.pop("seq_len")
    symbolic = infer_model_shapes(COMPONENT, params)
    assert symbolic["valid"] and "2≤T≤1024" in symbolic["symbols"]["T"]
    accepted = infer_model_shapes(COMPONENT, params, {"batch": 1000000, "sequence_length": 1024})
    assert accepted["valid"] and not accepted["dispatch_authorized"]
    assert accepted["parameter_count"] is not None and symbolic["parameter_count"] is None
    rejected = infer_model_shapes(COMPONENT, params, {"sequence_length": 1025})
    assert rejected["error_items"][0]["code"] == "SHAPE_ATTENTION_BUDGET"
    params = parameters(structure={"d_model": 512, "n_heads": 16, "n_layers": 8, "ffn_dim": 2048})
    assert infer_model_shapes(COMPONENT, params)["error_items"][0]["code"] == "SHAPE_PARAMETER_BUDGET"


@pytest.mark.parametrize("designed", [False, True])
def test_defaults_and_window_are_bound_to_the_real_executor_config(designed):
    from dsnnml.domain.anomaly_parameters import resolve_anomaly_parameters
    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector
    from dsnnml.service.anomaly_execution import build_anomaly_model_config

    params = parameters(True) if designed else {"sensor_variables": ["a", "b"]}
    params["seq_len"] = 3
    report = infer_model_shapes(COMPONENT, params, {"batch": 2})
    model = TransformerAnomalyDetector(build_anomaly_model_config(resolve_anomaly_parameters(params)))
    assert report["valid"] and report["parameter_count"] == sum(v.numel() for v in model.parameters())
    assert report["layers"][1]["parameter_shapes"]["pos_enc.learnable"] == list(model.pos_enc.learnable.shape)
    assert model.config.max_len == (16 if designed else 3)
    assert model.config.d_model == (8 if designed else 32)
