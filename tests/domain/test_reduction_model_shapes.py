"""DMD complex calls and RBF spatial axes must match actual minimal CPU math."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.domain.model_shapes import infer_model_shapes


def parameters(component, designed=False, automatic=False):
    config = dict(c=None if automatic else .4, ridge=1e-6) if component == "RBFLifter" else dict(
        n_modes=None if automatic else 2, energy_threshold=.9, dt=.25)
    if not designed:
        return config
    contract = "rbf-configuration-v1" if component == "RBFLifter" else "dmd-configuration-v1"
    raw = dict(schema_version="1.0", component_id="custom:shape-reduction", component_version="1",
               display_name="非神经结构", base_component=component, configuration=dict(config, contract=contract))
    return {"component_definition": validate_algorithm_definition(raw, require_digest=False)}


def check_report(report, model, inputs, call, operation_names):
    import torch
    from torch.overrides import TorchFunctionMode

    assert report["valid"], report
    before = {key: value.clone() for key, value in model.named_buffers()}
    seen = []

    class Capture(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            tensor = args[0] if args and isinstance(args[0], torch.Tensor) else None
            if isinstance(output, torch.Tensor):
                seen.append((func.__name__, [] if tensor is None else list(tensor.shape), list(output.shape),
                             None if tensor is None else str(tensor.dtype).split(".")[-1], str(output.dtype).split(".")[-1]))
            return output

    with torch.no_grad(), Capture():
        actual = call()
    expected = [(operation_names[row["operation"]], row["input_shape"], row["output_shape"], row["input_dtype"], row["output_dtype"])
                for row in report["layers"]]
    assert seen == expected
    assert list(report["output_shapes"].values()) == [list(actual.shape)]
    assert list(report["output_dtypes"].values()) == [str(actual.dtype).split(".")[-1]]
    assert report["buffer_shapes"] == {key: list(value.shape) for key, value in model.named_buffers()}
    assert report["buffer_dtypes"] == {key: str(value.dtype).split(".")[-1] for key, value in model.named_buffers()}
    assert report["parameter_count"] == sum(v.numel() for v in model.parameters()) == 0
    assert all(torch.equal(value, before[key]) for key, value in model.named_buffers())
    values = {**{"input_shapes." + k: list(v.shape) for k, v in inputs.items()},
              **{"buffer_shapes." + k: list(v.shape) for k, v in model.named_buffers()}}
    types = {**{"input_shapes." + k: str(v.dtype).split(".")[-1] for k, v in inputs.items()},
             **{"buffer_shapes." + k: str(v.dtype).split(".")[-1] for k, v in model.named_buffers()}}
    for row in report["layers"]:
        if row["input_source"] is not None:
            assert row["input_shape"] == values[row["input_source"]]
            assert row["input_dtype"] == types[row["input_source"]]
        for key, ref in row["side_input_sources"].items():
            assert row["side_input_shapes"][key] == values[ref]
            assert row["side_input_dtypes"][key] == types[ref]
        ref = f'layers[{row["index"]}].output_shape'
        values[ref], types[ref] = row["output_shape"], row["output_dtype"]
    return actual


@pytest.mark.parametrize("mode", ["predict", "reconstruct", "frequencies", "growth_rates"])
@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_dmd_fitted_calls_complex_shapes_and_types(mode, designed, automatic):
    import torch

    from dsnnml.models.reduction.dmd import DMDReducer

    t = torch.arange(12, dtype=torch.float32) * .4
    data = torch.stack([t.cos(), t.sin()], dim=1)
    params = parameters("DMDReducer", designed, automatic)
    original = copy.deepcopy(params)
    model, fit = DMDReducer.fit(data, n_modes=None if automatic else 2, energy_threshold=.9, dt=.25)
    dims = dict(features=2, fit_samples=12, retained_modes=fit.n_modes)
    if mode in {"predict", "reconstruct"}:
        dims["prediction_steps"] = 7
    report = infer_model_shapes("DMDReducer", params, dims, mode=mode)
    names = dict(ArangeSteps="arange", ToComplex64="to", UnsqueezeEigenvalues="unsqueeze", UnsqueezeSteps="unsqueeze",
        EigenvaluePowers="pow", UnsqueezeAmplitudes="unsqueeze", MultiplyAmplitudes="mul", TransposeModes="t",
        MatMulModes="matmul", RealPart="__get__", ImaginaryPart="__get__", DivideByTwoPi="div")
    actual = check_report(report, model, {}, lambda: getattr(model, mode)(7) if mode in {"predict", "reconstruct"} else getattr(model, mode)(), names)
    if mode in {"predict", "reconstruct"}:
        assert torch.allclose(actual, data[:7], atol=2e-4, rtol=2e-4)
    assert params == original and report["shape_status"] == "exact"


def test_dmd_reconstruct_default_is_rank_not_fit_samples():
    import torch

    from dsnnml.models.reduction.dmd import DMDReducer

    t = torch.arange(8, dtype=torch.float32) * .4
    model, _ = DMDReducer.fit(torch.stack([t.cos(), t.sin()], 1), n_modes=2)
    report = infer_model_shapes("DMDReducer", {"n_modes": 2}, dict(features=2, fit_samples=8), mode="reconstruct")
    assert report["valid"] and report["output_shapes"]["reconstruction"] == list(model.reconstruct().shape) == [2, 2]
    unknown = infer_model_shapes("DMDReducer", {}, dict(features=5, fit_samples=3), mode="reconstruct")
    assert unknown["valid"] and unknown["output_shapes"]["reconstruction"] == ["R", 5]
    assert "R≤2" in unknown["data_dependencies"]["R"]
    assert unknown["parameter_count"] == 0 and unknown["shape_status"] == "data_dependent"
    symbolic = infer_model_shapes("DMDReducer", {"n_modes": 2}, dict(features=2, prediction_steps="T"), mode="predict")
    assert symbolic["valid"] and symbolic["shape_status"] == "symbolic" and symbolic["input_shapes"] == {}


@pytest.mark.parametrize("mode", ["forward", "lift", "lift_channels"])
@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("coordinate", [1, 2, 3])
@pytest.mark.parametrize("sequence", [False, True])
def test_rbf_actual_spatial_axis_and_dtype(mode, designed, coordinate, sequence):
    import torch

    from dsnnml.models.reduction.rbf import RBFLifter

    source = torch.linspace(0, 1, 3)[:, None] * torch.arange(1, coordinate + 1)[None, :]
    target = torch.linspace(0, 1, 5)[:, None] * torch.arange(1, coordinate + 1)[None, :]
    params = parameters("RBFLifter", designed, automatic=sequence)
    original = copy.deepcopy(params)
    model, _ = RBFLifter.fit(source, target, c=None if sequence else .4, ridge=1e-6)
    dims = dict(batch=2, source_points=3, target_points=5, coordinate_dim=coordinate)
    shape = [2, 3] if sequence else [2]
    if sequence:
        dims["sequence_length"] = 3
    shape += [3]
    if mode == "lift_channels":
        dims["channels"] = 4
        shape += [4]
    field = torch.ones(*shape)
    report = infer_model_shapes("RBFLifter", params, dims, mode=mode)
    names = dict(TransposeSourceChannels="transpose", TransposeLiftOperator="t", MatMulLiftOperator="matmul", TransposeTargetChannels="transpose")
    actual = check_report(report, model, {"source_values": field}, lambda: getattr(model, mode)(field), names)
    expected = (field.transpose(-1, -2) @ model.lift_operator.T).transpose(-1, -2) if mode == "lift_channels" else field @ model.lift_operator.T
    assert torch.equal(actual, expected)
    assert report["shape_status"] == "exact" and report["data_dependencies"] == {} and params == original


@pytest.mark.parametrize("component,mode,params,dims,field", [
    ("DMDReducer", "forward", {}, {}, "mode"),
    ("DMDReducer", "predict", {}, {"features": 2}, "task_dimensions.prediction_steps"),
    ("DMDReducer", "reconstruct", {}, {"features": 2, "fit_samples": 2}, "task_dimensions.fit_samples"),
    ("DMDReducer", "predict", {}, {"features": 2, "prediction_steps": 0}, "task_dimensions.prediction_steps"),
    ("DMDReducer", "frequencies", {}, {"features": 2, "prediction_steps": 3}, "task_dimensions"),
    ("DMDReducer", "predict", {}, {"features": 2, "prediction_steps": 3, "batch": 1}, "task_dimensions"),
    ("DMDReducer", "predict", {}, {"features": 2, "prediction_steps": 3, "retained_modes": 3}, "task_dimensions.retained_modes"),
    ("DMDReducer", "predict", {"n_modes": 1}, {"features": 2, "prediction_steps": 3, "retained_modes": 2}, "task_dimensions.retained_modes"),
    ("RBFLifter", "forward", {}, {"source_points": 1}, "task_dimensions.source_points"),
    ("RBFLifter", "lift_channels", {}, {"source_points": 3, "target_points": 5, "coordinate_dim": 2}, "task_dimensions.channels"),
    ("RBFLifter", "lift", {}, {"source_points": 3, "target_points": 5, "coordinate_dim": 2, "channels": 4}, "task_dimensions"),
    ("RBFLifter", "forward", {}, {"source_points": 3, "target_points": 5, "coordinate_dim": 4}, "task_dimensions.coordinate_dim"),
    ("RBFLifter", "forward", {"field_variables": ["p"]}, {}, "parameters.field_variables"),
])
def test_invalid_modes_dimensions_and_conflicts(component, mode, params, dims, field):
    result = infer_model_shapes(component, params, dims, mode=mode)
    assert not result["valid"] and result["error_items"][0]["field"] == field


@pytest.mark.parametrize("component,field,value", [("DMDReducer", "dt", v) for v in (True, 0, float("nan"), "1")]
    + [("RBFLifter", "ridge", v) for v in (True, 0, 2, float("inf"))]
    + [("RBFLifter", "c", v) for v in (True, 0, float("nan"), -1)])
def test_configuration_ranges(component, field, value):
    result = infer_model_shapes(component, {field: value}, {}, mode="frequencies" if component == "DMDReducer" else "forward")
    assert not result["valid"] and result["error_items"][0]["field"] == "parameters." + field


def test_saved_definitions_bounds_and_examples():
    for component, mode, dims, config_field in (
        ("DMDReducer", "reconstruct", dict(features=2), "dt"),
        ("RBFLifter", "forward", dict(source_points=3, target_points=5, coordinate_dim=1), "c")):
        params = parameters(component, True)
        assert infer_model_shapes(component, params, dims, mode=mode)["definition_sha256"] == params["component_definition"]["definition_sha256"]
        assert not infer_model_shapes(component, {**params, config_field: 1.}, dims, mode=mode)["valid"]
        params["component_definition"]["definition_sha256"] = "0"*64
        assert not infer_model_shapes(component, params, dims, mode=mode)["valid"]
    huge = infer_model_shapes("RBFLifter", {}, dict(source_points=10000, target_points=10000, coordinate_dim=1))
    assert not huge["valid"] and huge["error_items"][0]["code"] == "SHAPE_ELEMENT_BUDGET"
    symbolic = infer_model_shapes("RBFLifter", {}, dict(source_points=3, target_points=5, coordinate_dim=1))
    assert symbolic["valid"] and symbolic["data_dependencies"] == {} and symbolic["parameter_count"] == 0
    large = infer_model_shapes("DMDReducer", {"n_modes": 1}, dict(features=1000000, prediction_steps=1000000), mode="predict")
    assert large["valid"] and large["output_shapes"]["predictions"] == [1000000, 1000000]
    for name in ("dmd_predict_shape_request.json", "dmd_reconstruct_shape_request.json", "rbf_lift_shape_request.json", "rbf_channels_shape_request.json"):
        body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
        result = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
        assert result["valid"] and result["parameter_count"] == 0
