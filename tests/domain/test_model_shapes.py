"""Static CNN explanations must match actual model.forward without changing training."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.domain.model_shapes import infer_model_shapes


def parameters(dimension=2, *, designed=True, pool="max", norm=True):
    result = {"input_variables": ["p", "t"], "output_variables": ["y", "z"]}
    if designed:
        result["component_definition"] = validate_cnn_definition({
            "schema_version": "1.0", "component_id": "custom:shape-cnn", "component_version": "v1",
            "display_name": "Shape验收CNN", "base_component": "CNNFieldEncoder",
            "architecture": {"contract": "cnn-sequential-v1", "spatial_dimension": dimension,
                "blocks": [{"out_channels": 3, "kernel_size": [3] + [1] * (dimension - 1),
                            "batch_norm": norm, "activation": "tanh"},
                           {"out_channels": 4, "kernel_size": 1, "batch_norm": not norm, "activation": "relu"}],
                "global_pool": pool, "head": {"hidden_dims": [5, 3], "activation": "tanh", "dropout": .2}}},
            require_digest=False)
    else:
        result.update(channels=[3, 4], kernel_size=3)
    return result


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("pool", ["avg", "max"])
@pytest.mark.parametrize("norm", [True, False])
def test_designed_layers_match_real_cpu_forward(dimension, pool, norm):
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model

    params = parameters(dimension, pool=pool, norm=norm)
    spatial = [4] * dimension
    report = infer_model_shapes("CNNFieldEncoder", params, {"batch": 2, "spatial_shape": spatial})
    assert report["valid"] and report["shape_status"] == "exact"
    model = build_cnn_model(params).eval()
    observed = []
    handles = []
    for path, module in model.named_modules():
        if path and not list(module.children()):
            def hook(module, inputs, output, path=path):
                observed.append((path, type(module).__name__, list(inputs[0].shape), list(output.shape),
                                 sum(p.numel() for p in module.parameters(recurse=False))))
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        output = model(torch.zeros(2, 2, *spatial))
    for handle in handles:
        handle.remove()
    expected = [(layer["module_path"], layer["operation"], layer["input_shape"], layer["output_shape"],
                 layer["parameter_count"]) for layer in report["layers"] if layer["operation_kind"] == "module"]
    assert expected == observed
    assert report["output_shapes"]["predictions"] == list(output.shape)
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    for left, right in zip(report["layers"], report["layers"][1:]):
        assert left["output_shape"] == right["input_shape"]


def test_builtin_paths_and_parameter_count_match_real_model():
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model

    params = parameters(designed=False)
    report = infer_model_shapes("CNNFieldEncoder", params, {"batch": 2, "spatial_shape": [4, 5]})
    model = build_cnn_model(params).eval()
    assert report["valid"] and report["definition_sha256"] is None
    assert report["layers"][-1]["module_path"] == "head"
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        assert report["output_shapes"]["predictions"] == list(model(torch.zeros(2, 2, 4, 5)).shape)


def test_symbolic_defaults_identity_and_input_ownership():
    params = parameters()
    before = copy.deepcopy(params)
    report = infer_model_shapes("CNNFieldEncoder", params)
    assert report["valid"] and report["shape_status"] == "symbolic"
    assert report["input_shapes"]["input"] == ["B", 2, "H", "W"]
    assert report["output_shapes"]["predictions"] == ["B", 2]
    assert report["intermediate_shapes"]["pooled_features"] == ["B", 4]
    assert report["definition_sha256"] == params["component_definition"]["definition_sha256"]
    assert report == infer_model_shapes("CNNFieldEncoder", params) and params == before
    assert not report["side_effects"] and not report["dispatch_authorized"]


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "2", "__import__('os')", 1000001])
def test_invalid_batch_is_not_coerced_or_executed(value):
    report = infer_model_shapes("CNNFieldEncoder", parameters(), {"batch": value})
    assert not report["valid"] and report["shape_status"] == "unresolved"
    assert report["error_items"][0]["field"] == "task_dimensions.batch"
    assert not report["layers"] and report["parameter_count"] is None


@pytest.mark.parametrize("mutation,dimensions", [
    ({"epochs": 2}, {}), ({"stride": 2}, {}), ({"channels": [3]}, {}),
    ({"input_variables": ["a", " a"]}, {}), ({"grid_length": 4}, {}),
    ({"grid_height": 4}, {"spatial_shape": [5, 4]}),
    ({"grid_height": None}, {}),
    ({}, {"spatial_shape": [4]}), ({}, {"spatial_shape": [True, 4]}),
    ({}, {"spatial_shape": ["L", "W"]}), ({}, {"spatial_shape": [1, 4]}),
    ({}, {"sequence_length": 2}),
])
def test_invalid_or_conflicting_configuration_is_not_silently_ignored(mutation, dimensions):
    params = parameters()
    params.update(mutation)
    report = infer_model_shapes("CNNFieldEncoder", params, dimensions)
    assert not report["valid"] and report["error_items"] and not report["layers"]


def test_tampered_definition_and_unsupported_component_fail_closed():
    params = parameters()
    params["component_definition"]["architecture"]["blocks"][0]["out_channels"] = 5
    assert not infer_model_shapes("CNNFieldEncoder", params)["valid"]
    report = infer_model_shapes("Transformer", {})
    assert report["error_items"][0]["code"] == "SHAPE_COMPONENT_UNSUPPORTED"
    assert report["shape_status"] == "unresolved"


def test_static_scale_budget_and_published_example():
    params = parameters(designed=False)
    params.update(channels=[512, 512], kernel_size=7)
    report = infer_model_shapes("CNNFieldEncoder", params)
    assert not report["valid"] and report["error_items"][0]["code"] == "SHAPE_PARAMETER_BUDGET"
    path = Path(__file__).resolve().parents[2] / "examples/api_integration/cnn_shape_request.json"
    example = json.loads(path.read_text(encoding="utf-8"))
    report = infer_model_shapes(example["component"], example["parameters"], example["task_dimensions"])
    assert report["valid"] and report["parameter_count"] == 1402 and len(report["layers"]) == 9
    example["task_dimensions"] = {"batch": 1000000, "spatial_shape": [1000000, 1000000]}
    report = infer_model_shapes(example["component"], example["parameters"], example["task_dimensions"])
    assert report["valid"] and report["parameter_count"] == 1402  # Arithmetic only, never tensor allocation.


def test_custom_direct_head_matches_real_forward():
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model

    params = parameters(1)
    draft = params["component_definition"]
    draft.pop("definition_sha256")
    draft["architecture"]["head"].update(hidden_dims=[], dropout=0.)
    params["component_definition"] = validate_cnn_definition(draft, require_digest=False)
    report = infer_model_shapes("CNNFieldEncoder", params, {"batch": 2, "spatial_shape": [4]})
    model = build_cnn_model(params).eval()
    assert report["valid"] and report["layers"][-1]["module_path"] == "head.0"
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        assert report["output_shapes"]["predictions"] == list(model(torch.zeros(2, 2, 4)).shape)


def test_pure_inference_works_without_torch_or_numpy():
    # The existing package bootstrap optionally imports Torch for ONNX compatibility.
    # Do not change that training behavior; prove this feature needs neither library.
    code = """
import builtins
import sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'numpy'}:
        raise ModuleNotFoundError('numerical imports forbidden', name=name.split('.')[0])
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from dsnnml.domain.model_shapes import infer_model_shapes
r = infer_model_shapes('CNNFieldEncoder', dict(input_variables=['x'], output_variables=['y']))
assert r['valid']
r = infer_model_shapes('LSTMBlackbox', dict(input_variables=['x'], output_variables=['y']), mode='step')
assert r['valid'] and r['output_shapes']['predictions'] == [1, 1]
r = infer_model_shapes('TransformerAnomalyDetector', dict(sensor_variables=['x']))
assert r['valid'] and r['output_shapes']['reconstruction'] == ['B', 'T', 1]
r = infer_model_shapes('GNNTopologyModel', dict(condition_variables=['x'], field_variables=['p']))
assert r['valid'] and r['shape_status'] == 'data_dependent'
r = infer_model_shapes('SACAgent', {}, dict(state_dim=2, action_dim=1), mode='networks')
assert r['valid'] and r['parameter_count'] == 6087
r = infer_model_shapes('PODReducer', {}, dict(features=5), mode='encode')
assert r['valid'] and r['output_shapes']['coefficients'] == ['B', 'R'] and r['parameter_count'] == 0
r = infer_model_shapes('DMDReducer', {}, dict(features=2, prediction_steps=3), mode='predict')
assert r['valid'] and r['output_shapes']['predictions'] == [3, 2] and r['shape_status'] == 'data_dependent'
r = infer_model_shapes('RBFLifter', {}, dict(source_points=3, target_points=5, coordinate_dim=1))
assert r['valid'] and r['output_shapes']['target_values'] == ['B', 5]
for component in ('KrylovReducer', 'BalancedTruncationReducer'):
    r = infer_model_shapes(component, dict(order=2), dict(states=4, inputs=1, outputs=1), mode='transfer_function')
    assert r['valid'] and r['output_shapes']['response'] == ['F', 1, 1]
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
r = infer_model_shapes('ModalTruncationCompensator', dict(n_low=1), dict(pod_modes=3))
assert r['valid'] and r['output_shapes']['high_coefficients'] == ['B', 2]
r = infer_model_shapes('PODProjection', dict(sample_period_seconds=.1), dict(states=3, pod_modes=2, inputs=1, outputs=2, trajectory_steps=4), mode='rollout')
assert r['valid'] and r['output_shapes']['states'] == [5, 3]
r = infer_model_shapes('PODIdentification', dict(sample_period_seconds=.1), dict(states=3, pod_modes=2, inputs=1, outputs=2, training_trajectory_steps=[3, 4]), mode='identify')
assert r['valid'] and r['output_shapes']['A'] == [2, 2]
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=20, capture_output=True)
