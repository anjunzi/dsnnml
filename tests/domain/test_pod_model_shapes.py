"""POD Shapes distinguish fitted buffers, projection calls and data-dependent rank."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.algorithm_definition import (
    snapshot_dimension_plan,
    validate_algorithm_definition,
)
from dsnnml.domain.model_shapes import infer_model_shapes


def parameters(designed=False, modes=2):
    config = dict(n_modes=modes, energy_threshold=.9)
    if not designed:
        return config
    definition = dict(schema_version="1.0", component_id="custom:pod-shape", component_version="1",
        display_name="POD维度验收", base_component="PODReducer",
        configuration=dict(config, contract="pod-configuration-v1"))
    return {"component_definition": validate_algorithm_definition(definition, require_digest=False)}


@pytest.mark.parametrize("mode", ["forward", "encode", "decode"])
@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("sequence", [False, True])
@pytest.mark.parametrize("modes", [None, 2])
def test_real_fitted_calls_and_each_tensor_operation(mode, designed, sequence, modes):
    import torch
    from torch.overrides import TorchFunctionMode

    from dsnnml.models.reduction.pod import PODReducer

    data = torch.sin(torch.arange(35, dtype=torch.float32).reshape(7, 5) / 4)
    model, fitted = PODReducer.fit(data, n_modes=modes, energy_threshold=.9)
    params = parameters(designed, modes)
    original = copy.deepcopy(params)
    dims = dict(batch=2, features=5, fit_samples=7, pod_modes=fitted.n_modes)
    if sequence:
        dims["sequence_length"] = 3
    report = infer_model_shapes("PODReducer", params, dims, mode=mode)
    assert report["valid"], report
    snapshots = {key: value.clone() for key, value in model.named_buffers()}
    leading = (2, 3) if sequence else (2,)
    field = torch.ones(*leading, 5) / 3
    coeff = model.encode(field)
    seen = []

    class Capture(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if func.__name__ in {"sub", "matmul", "t", "add"}:
                seen.append((func.__name__, list(args[0].shape), list(result.shape)))
            return result

    with torch.no_grad(), Capture():
        result = getattr(model, mode)(coeff if mode == "decode" else field)
    operations = {"SubtractFieldMean": "sub", "MatMulBasis": "matmul", "TransposeBasis": "t",
                  "MatMulTransposedBasis": "matmul", "AddFieldMean": "add"}
    assert seen == [(operations[row["operation"]], row["input_shape"], row["output_shape"]) for row in report["layers"]]
    assert report["output_shapes"] == {"coefficients" if mode == "encode" else "reconstruction": list(result.shape)}
    assert report["parameter_count"] == sum(p.numel() for p in model.parameters()) == 0
    assert report["shape_status"] == "exact"
    assert report["buffer_shapes"] == {key: list(value.shape) for key, value in model.named_buffers()}
    assert all(torch.equal(value, snapshots[key]) for key, value in model.named_buffers())
    values = {**{"input_shapes." + k: v for k, v in report["input_shapes"].items()},
              **{"buffer_shapes." + k: v for k, v in report["buffer_shapes"].items()}}
    for row in report["layers"]:
        assert row["module_path"] is None and row["operation_kind"] == "functional" and row["parameter_count"] == 0
        assert row["input_shape"] == values[row["input_source"]]
        for key, ref in row["side_input_sources"].items():
            assert row["side_input_shapes"][key] == values[ref]
        values[f'layers[{row["index"]}].output_shape'] = row["output_shape"]
    assert params == original
    assert torch.allclose(result, coeff if mode == "encode" else coeff @ model.basis.T + model.field_mean)


@pytest.mark.parametrize("sequence", [False, True])
def test_decoder_uses_upstream_decode_not_a_new_model(sequence):
    import torch

    from dsnnml.models.reduction.pod import PODReducer

    model, _ = PODReducer.fit(torch.arange(20, dtype=torch.float32).reshape(4, 5), n_modes=2)
    dims = dict(batch=2, features=5, pod_modes=2)
    if sequence:
        dims["sequence_length"] = 3
    report = infer_model_shapes("PODDecoder", {}, dims, mode="decode")
    coeff = torch.ones(2, 3, 2) if sequence else torch.ones(2, 2)
    assert report["valid"] and report["output_shapes"]["reconstruction"] == list(model.decode(coeff).shape)
    assert report["definition_sha256"] is None
    assert report["buffer_shapes"] == {key: list(getattr(model, key).shape) for key in ("field_mean", "basis")}
    assert [row["operation"] for row in report["layers"]] == ["TransposeBasis", "MatMulTransposedBasis", "AddFieldMean"]


@pytest.mark.parametrize("component,mode", [("PODReducer", "forward"), ("PODReducer", "encode"), ("PODReducer", "decode"), ("PODDecoder", "decode")])
def test_unknown_rank_preserved_even_when_final_shape_known(component, mode):
    result = infer_model_shapes(component, {}, dict(features=5, fit_samples=3, sequence_length="T"), mode=mode)
    assert result["valid"] and result["shape_status"] == "data_dependent"
    assert result["parameter_count"] == 0 and result["buffer_shapes"]["basis"] == [5, "R"]
    assert "R≤3" in result["data_dependencies"]["R"]
    assert result["output_shapes"] == {"coefficients" if mode == "encode" else "reconstruction": ["B", "T", "R" if mode == "encode" else 5]}
    assert any(row["shape_status"] == "data_dependent" for row in result["layers"])


def test_fixed_rank_is_not_numerical_rank_and_zero_energy_is_not_guessed():
    import torch

    from dsnnml.models.reduction.pod import PODReducer

    model, fitted = PODReducer.fit(torch.zeros(3, 5), n_modes=3)
    report = infer_model_shapes("PODReducer", {"n_modes": 3}, dict(features=5, fit_samples=3), mode="encode")
    assert report["valid"] and report["output_shapes"]["coefficients"] == ["B", fitted.n_modes]
    assert model.basis.shape == (5, 3) and fitted.energy_captured == 0
    auto = infer_model_shapes("PODReducer", {}, dict(features=5, fit_samples=3))
    assert auto["shape_status"] == "data_dependent" and auto["buffer_shapes"]["basis"] == [5, "R"]


@pytest.mark.parametrize("field,bad", [("features", v) for v in (None, True, 0, 1000001, "5", 5.)]
    + [("fit_samples", v) for v in (None, True, 1, 1000001, "3")]
    + [("pod_modes", v) for v in (None, True, 0, 4, "2", 2., 1000001)]
    + [("sequence_length", v) for v in (0, True, "bad")])
def test_dimension_validation(field, bad):
    result = infer_model_shapes("PODReducer", {}, {**dict(features=5, fit_samples=3), field: bad})
    assert not result["valid"] and result["error_items"][0]["field"] == "task_dimensions." + field


@pytest.mark.parametrize("params", [{"n_modes": v} for v in (True, 0, 4097, "2", 2.)]
    + [{"energy_threshold": v} for v in (None, True, 0, 1.1, float("nan"), float("inf"))]
    + [{name: 1} for name in ("columns", "fit", "epochs", "basis", "field_mean", "features", "field_variables")])
def test_configuration_validation(params):
    result = infer_model_shapes("PODReducer", params, dict(features=5))
    assert not result["valid"] and result["error_items"][0]["field"].startswith("parameters.")


def test_conflicts_custom_identity_and_decoder_parameters():
    params = parameters(True)
    for extra in ({"n_modes": 2}, {"energy_threshold": .9},
                  {"component_definition": {**params["component_definition"], "definition_sha256": "0"*64}}):
        result = infer_model_shapes("PODReducer", {**params, **extra}, dict(features=5))
        assert not result["valid"] and result["error_items"][0]["field"] == "parameters.component_definition"
    result = infer_model_shapes("PODReducer", params, dict(features=5, pod_modes=1))
    assert not result["valid"] and result["error_items"][0]["field"] == "task_dimensions.pod_modes"
    for raw in (params, {"n_modes": 2}):
        assert not infer_model_shapes("PODDecoder", raw, dict(features=5), mode="decode")["valid"]
    assert not infer_model_shapes("PODDecoder", {}, dict(features=5))["valid"]
    for key in ("state_dim", "spatial_shape"):
        assert not infer_model_shapes("PODReducer", {}, dict(features=5, **{key: 2}))["valid"]


def test_shared_budget_and_examples():
    assert snapshot_dimension_plan("PODReducer", None, samples=None, features=5) == {
        "available_modes": 5, "array_elements": {"snapshot_elements": None, "basis_or_modes_elements_upper_bound": 25}}
    result = infer_model_shapes("PODReducer", {}, dict(features=5000))
    assert not result["valid"] and result["error_items"][0]["code"] == "SHAPE_ELEMENT_BUDGET"
    result = infer_model_shapes("PODReducer", {"n_modes": 1}, dict(batch=1000000, features=1000000))
    assert result["valid"] and result["output_shapes"]["reconstruction"] == [1000000, 1000000]
    for name in ("pod_encode_shape_request.json", "pod_projection_shape_request.json", "pod_decoder_shape_request.json"):
        body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
        report = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
        assert report["valid"] and report["parameter_count"] == 0
