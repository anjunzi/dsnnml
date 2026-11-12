"""Static fixed-POD projection must preserve actual affine and trajectory semantics."""

import json
from pathlib import Path

import numpy as np
import pytest

from dsnnml.domain.fixed_pod_geometry import projection_dimensions_valid, projection_rollout_cost
from dsnnml.domain.model_shapes import infer_model_shapes
from tests.domain.test_rom_model_shapes import assert_references
from tests.models.test_pod_projection import models


def report(mode, **dimensions):
    return infer_model_shapes("PODProjection", dict(sample_period_seconds=.25),
        dict(states=2, pod_modes=1, inputs=1, outputs=1, **dimensions), mode=mode)


@pytest.mark.parametrize("batch", [None, 1, 3])
@pytest.mark.parametrize("mode", ["encode", "decode", "derivative", "output", "step"])
def test_actual_calls_and_every_arithmetic_row(mode, batch):
    from dsnnml.models.reduction.pod_projection import project_pod_lti

    rom = project_pod_lti(*models(), sample_period_seconds=.25)
    result = report(mode, **({} if batch is None else dict(batch=batch)))
    assert result["valid"] and result["shape_status"] == "exact", result
    buffers = {key: getattr(rom, key) for key in result["buffer_shapes"]}
    assert result["buffer_shapes"] == {key: list(value.shape) for key, value in buffers.items()}
    values = {"buffer_shapes." + key: value for key, value in buffers.items()}
    inputs = {key: np.ones(shape, dtype=np.float64) for key, shape in result["input_shapes"].items()}
    values.update({"input_shapes." + key: value for key, value in inputs.items()})
    last = None
    for row in result["layers"]:
        main = values[row["input_source"]]
        sides = {key: values[ref] for key, ref in row["side_input_sources"].items()}
        operation = row["operation"]
        if operation.startswith("Transpose"):
            actual = main.T
        elif operation == "SubtractMean":
            actual = main - sides["mean"]
        elif operation in {"RestoreMean", "SumStateAndControl", "AddAffineOffset"}:
            actual = main + next(iter(sides.values()))
        else:
            actual = main @ next(iter(sides.values()))
        assert list(main.shape) == row["input_shape"]
        assert list(actual.shape) == row["output_shape"] and str(actual.dtype) == row["output_dtype"] == "float64"
        values[f'layers[{row["index"]}].output_shape'] = actual
        last = actual
    args = [inputs["state"]] if mode == "encode" else [inputs["coefficients"]]
    if "control" in inputs:
        args.append(inputs["control"])
    expected = getattr(rom, mode)(*args)
    np.testing.assert_allclose(last, expected)
    assert list(result["output_shapes"].values()) == [list(expected.shape)]
    assert result["parameter_count"] == 0 and not result["data_dependencies"]
    assert_references(result)


def test_projection_build_matrices_and_exponential(monkeypatch):
    from dsnnml.models.reduction import pod_projection as module

    captured = []
    original = module.expm

    def capture(value):
        output = original(value)
        captured.append((value.copy(), output.copy()))
        return output

    monkeypatch.setattr(module, "expm", capture)
    system, pod = models()
    rom = module.project_pod_lti(system, pod, sample_period_seconds=.25)
    result = report("project")
    assert result["valid"] and result["execution_scope"] == "algorithm_stages"
    assert result["output_shapes"] == {key: list(getattr(rom, key).shape) for key in result["output_shapes"]}
    rows = {r["operation"]: r for r in result["layers"]}
    assert rows["MatrixExponential"]["input_shape"] == list(captured[0][0].shape) == [3, 3]
    assert rows["MatrixExponential"]["output_shape"] == list(captured[0][1].shape)
    np.testing.assert_allclose(captured[0][0][:1, :1] / .25, rom.A)
    np.testing.assert_allclose(captured[0][0][:1, 1:2] / .25, rom.B)
    np.testing.assert_allclose(captured[0][0][:1, -1] / .25, rom.drift)
    np.testing.assert_allclose(captured[0][1][:1, :1], rom.step_A)
    np.testing.assert_allclose(captured[0][1][:1, 1:2], rom.step_B)
    np.testing.assert_allclose(captured[0][1][:1, -1], rom.step_drift)
    assert np.any(rom.drift != 0) and np.any(rom.output_offset != 0)
    assert not result["buffer_shapes"] and result["input_shapes"]["basis"] == list(pod.basis.shape)
    assert_references(result)


@pytest.mark.parametrize("steps", [1, 4])
def test_rollout_time_alignment_loop_and_no_teacher_forcing(monkeypatch, steps):
    from dsnnml.models.reduction import pod_projection as module

    rom = module.project_pod_lti(*models(), sample_period_seconds=.25)
    seen = []
    for name in ("encode", "output", "step", "decode"):
        original = getattr(module._ProjectedPODLTI, name)
        def wrapped(self, *args, _name=name, _original=original):
            out = _original(self, *args)
            seen.append((_name, [list(np.asarray(v).shape) for v in args], list(out.shape)))
            return out
        monkeypatch.setattr(module._ProjectedPODLTI, name, wrapped)
    controls = np.arange(steps, dtype=np.float64).reshape(steps, 1)
    actual = rom.rollout([5., 2.], controls, times_seconds=np.arange(steps + 1) * .25)
    result = report("rollout", trajectory_steps=steps)
    assert result["valid"] and result["execution_scope"] == "algorithm_stages"
    assert result["output_shapes"] == {key: list(value.shape) for key, value in actual.items() if isinstance(value, np.ndarray)}
    assert seen == [("encode", [[2]], [1])] + [("output", [[1], [1]], [1]), ("step", [[1], [1]], [1])] * steps + [("decode", [[steps + 1, 1]], [steps + 1, 2])]
    loop = [row for row in result["layers"] if row.get("loop_group")]
    assert len(loop) == 16 and all(row["repeat_count"] == steps for row in loop)
    np.testing.assert_array_equal(actual["output_times_seconds"], actual["times_seconds"][:-1])
    assert actual["initial_projection_residual"][1] == 2.
    assert_references(result)


@pytest.mark.parametrize("field,value", [("states", 0), ("states", 2049), ("pod_modes", "R"), ("pod_modes", 3),
    ("inputs", 129), ("outputs", 513), ("batch", True), ("sequence_length", 2)])
def test_dimension_rejection(field, value):
    dims = dict(states=2, pod_modes=1, inputs=1, outputs=1)
    dims[field] = value
    result = infer_model_shapes("PODProjection", dict(sample_period_seconds=.25), dims, mode="step")
    assert not result["valid"]


@pytest.mark.parametrize("dt", [True, 0, -1, "1", float("nan"), float("inf"), 10**400])
def test_period_rejection(dt):
    result = infer_model_shapes("PODProjection", dict(sample_period_seconds=dt), dict(states=2, pod_modes=1, inputs=1, outputs=1), mode="project")
    assert not result["valid"] and result["error_items"][0]["field"] == "parameters.sample_period_seconds"


def test_budget_boundaries_and_no_unsupported_modes_or_shapes():
    assert projection_dimensions_valid(2048, 256, 128, 512)
    assert not projection_dimensions_valid(2048, 257, 128, 512)
    assert projection_rollout_cost(4, 3, 2, 1, 2) == dict(return_elements=33, multiply_adds=78)
    for mode, dims in (("forward", {}), ("project", dict(batch=1)), ("rollout", dict(batch=1)),
                       ("rollout", {}), ("rollout", dict(trajectory_steps="T")),
                       ("rollout", dict(trajectory_steps=10001)), ("encode", dict(batch=1000000))):
        assert not report(mode, **dims)["valid"]
    for dims in (dict(states=2048, pod_modes=1, inputs=1, outputs=1, trajectory_steps=1000),
                 dict(states=256, pod_modes=256, inputs=1, outputs=1, trajectory_steps=500)):
        rejected = infer_model_shapes("PODProjection", dict(sample_period_seconds=.1), dims, mode="rollout")
        assert not rejected["valid"] and rejected["error_items"][0]["code"] == "SHAPE_ELEMENT_BUDGET"
    symbolic = report("step", batch="B")
    assert symbolic["valid"] and symbolic["output_shapes"]["next_coefficients"] == ["B", 1]
    for name in ("pod_project_shape_request.json", "pod_step_shape_request.json", "pod_rollout_shape_request.json"):
        body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
        result = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
        assert result["valid"]
