"""Static sampled-POD explanations against real small CPU least-squares and rollout."""

import json
from pathlib import Path

import numpy as np
import pytest

from dsnnml.domain.fixed_pod_geometry import identification_fit_cost, identification_rollout_cost
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.models.reduction.pod_identification import identify_pod_dynamics
from tests.domain.test_rom_model_shapes import assert_references


def request(mode="identify", **dimensions):
    return dict(component="PODIdentification", mode=mode, parameters=dict(sample_period_seconds=.25),
                task_dimensions=dict(states=3, pod_modes=2, inputs=2, outputs=3, **dimensions))


def infer(body):
    return infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])


def data(steps=(6, 7)):
    rng = np.random.RandomState(123)
    basis, mean = np.eye(3)[:, :2], np.array([3., -2., 4.])
    a = np.array([[.7, .1], [-.1, .6]])
    b, c, d = rng.randn(2, 2), rng.randn(3, 2), rng.randn(3, 2)
    trajectories = []
    for count in steps:
        controls = rng.randn(count, 2)
        z, y = [rng.randn(2)], []
        for u in controls:
            y.append(c @ z[-1] + d @ u + np.array([1., -3., 5.]))
            z.append(a @ z[-1] + b @ u + [.2, -.4])
        trajectories.append(dict(states=np.asarray(z) @ basis.T + mean, controls=controls,
                                 outputs=np.asarray(y), times_seconds=np.arange(count + 1) * .25))
    return basis, mean, trajectories


def check_row(row, actual, values):
    assert list(actual.shape) == row["output_shape"], row
    assert str(actual.dtype) == row["output_dtype"] == "float64"
    if row["input_source"]:
        assert list(values[row["input_source"]].shape) == row["input_shape"]
    for key, ref in row["side_input_sources"].items():
        assert list(values[ref].shape) == row["side_input_shapes"][key]
    values[f'layers[{row["index"]}].output_shape'] = actual


@pytest.mark.parametrize("steps", [(5,), (6, 7), (1, 2, 3, 4)])
def test_identify_every_row_and_actual_solver_boundaries(monkeypatch, steps):
    basis, mean, trajectories = data(steps)
    original, captured = np.linalg.lstsq, []
    def capture(q, target, **kwargs):
        out = original(q, target, **kwargs)
        captured.append((q.copy(), target.copy(), out))
        return out
    monkeypatch.setattr(np.linalg, "lstsq", capture)
    model, fitted = identify_pod_dynamics(basis, mean, trajectories, sample_period_seconds=.25)
    result = infer(request(training_trajectory_steps=list(steps)))
    assert result["valid"] and result["shape_status"] == "exact" and result["parameter_count"] == 0
    assert not result["buffer_shapes"] and not result["data_dependencies"]
    inputs = dict(basis=basis, mean=mean)
    for i, trajectory in enumerate(trajectories):
        inputs.update({f"trajectories[{i}].{key}": value for key, value in trajectory.items()})
    assert result["input_shapes"] == {k: list(v.shape) for k, v in inputs.items()}
    expected = {k: list(getattr(model, k).shape) for k in ("basis", "mean", "A", "B", "C", "D", "drift", "output_offset")}
    expected.update({"fit.coefficient_rmse": [2], "fit.output_rmse": [3]})
    assert result["output_shapes"] == expected and fitted["transition_count"] == sum(steps)
    values = {"input_shapes." + k: v for k, v in inputs.items()}
    for row in result["layers"]:
        main = values.get(row["input_source"])
        side = {k: values[v] for k, v in row["side_input_sources"].items()}
        op = row["operation"]
        if op == "SubtractMean":
            value = main - side["mean"]
        elif op == "ProjectCoefficients":
            value = main @ side["basis"]
        elif op == "SliceCurrentCoefficients":
            value = main[:-1]
        elif op == "SliceNextCoefficients":
            value = main[1:]
        elif op == "OnesAffineColumn":
            index = int(row["call_group"].split("[")[1][:-1])
            value = np.ones(steps[index])
        elif op in {"ColumnStackDesign", "ColumnStackTargets"}:
            value = np.column_stack([main] + list(side.values()))
        elif op.startswith("StackIndependent"):
            value = np.vstack(list(side.values()))
        elif op == "AbsoluteDesign":
            value = np.abs(main)
        elif op == "ColumnMaximum":
            value = main.max(axis=0)
        elif op in {"ScaleDesignColumns", "UndoColumnScaling"}:
            value = main / side["scale"]
        elif op == "FullRankLeastSquares":
            np.testing.assert_array_equal(main, captured[0][0])
            np.testing.assert_array_equal(side["target"], captured[0][1])
            value = captured[0][2][0]
            assert row["additional_output_shapes"]["singular"] == list(captured[0][2][3].shape)
        elif op == "ExpandColumnScale":
            value = main[:, None]
        elif op == "TrainingPrediction":
            value = main @ side["weights"]
        elif op == "TrainingResidual":
            value = main - side["target"]
        elif op == "SquaredResidual":
            value = main * main
        elif op == "MeanSquaredResidual":
            value = main.mean(axis=0)
        elif op == "RootMeanSquaredResidual":
            value = np.sqrt(main)
        elif op.startswith("SliceWeights:"):
            key = op.split(":")[1]
            value = {"A": main[:2, :2], "B": main[2:4, :2], "drift": main[-1, :2],
                     "C": main[:2, 2:], "D": main[2:4, 2:], "output_offset": main[-1, 2:]}[key]
            if key in {"drift", "output_offset"}:
                np.testing.assert_array_equal(value, getattr(model, key))
        elif op.startswith("TransposeOperator:"):
            value = main.T
            np.testing.assert_array_equal(value, getattr(model, op.split(":")[1]))
        else:
            assert op in {"SliceCoefficientRMSE", "SliceOutputRMSE"}
            value = main[:2] if op == "SliceCoefficientRMSE" else main[2:]
            np.testing.assert_array_equal(value, fitted["coefficient_rmse" if op == "SliceCoefficientRMSE" else "output_rmse"])
        check_row(row, value, values)
    assert len(captured) == 1 and fitted["scope"] == "training_only"
    assert_references(result)


@pytest.mark.parametrize("steps", [1, 3, 5])
def test_every_rollout_operation_matches_actual_open_loop(steps):
    model, _ = identify_pod_dynamics(*data(), sample_period_seconds=.25)
    heldout = data((steps,))[2][0]
    initial = heldout["states"][0].copy()
    initial[-1] += 9  # Discarded coordinate: rollout output does not include residual.
    actual = model.rollout(initial, heldout["controls"], times_seconds=heldout["times_seconds"])
    result = infer(request("rollout", trajectory_steps=steps))
    assert result["valid"] and result["shape_status"] == "exact"
    assert result["output_shapes"] == {k: list(v.shape) for k, v in actual.items() if isinstance(v, np.ndarray)}
    assert result["buffer_shapes"] == {k: list(getattr(model, k).shape) for k in result["buffer_shapes"]}
    values = {"buffer_shapes." + k: getattr(model, k) for k in result["buffer_shapes"]}
    values.update({"input_shapes.initial_state": initial, "input_shapes.controls": heldout["controls"],
                   "input_shapes.times_seconds": heldout["times_seconds"]})
    loop = [row for row in result["layers"] if row.get("loop_group")]
    assert len(loop) == 12 and all(row["repeat_count"] == steps for row in loop)
    def evaluate(row, index=0):
        main = values.get(row["input_source"])
        side = {k: values[v] for k, v in row["side_input_sources"].items()}
        op = row["operation"]
        if op == "SubtractMean":
            value = main - side["mean"]
        elif op in {"ProjectInitialCoefficients", "ReconstructCenteredStates"} or op.startswith("Apply"):
            value = main @ next(iter(side.values()))
        elif op == "AllocateCoefficientHistory":
            value = np.empty((steps + 1, 2))
        elif op == "AllocateOutputs":
            value = np.empty((steps, 3))
        elif op in {"ReadCurrentCoefficients", "ReadIntervalControl"}:
            value = main[index]
        elif op.startswith(("SumTerms:", "AddAffineOffset:")) or op == "RestoreMean":
            value = main + next(iter(side.values()))
        elif op.startswith("Write"):
            value = main
            value[0 if op == "WriteInitialCoefficients" else index + (op == "WriteNextCoefficients")] = side["value"]
        else:
            assert op == "TransposeBasis"
            value = main.T
        check_row(row, value, values)
    for row in result["layers"][:loop[0]["index"]]:
        evaluate(row)
    for index in range(steps):
        for row in loop:
            evaluate(row, index)
    for row in result["layers"][loop[-1]["index"] + 1:]:
        evaluate(row)
    operations = {row["operation"]: values[f'layers[{row["index"]}].output_shape'] for row in result["layers"]}
    for key, op in (("coefficients", "WriteNextCoefficients"), ("outputs", "WriteIntervalOutput"), ("states", "RestoreMean")):
        np.testing.assert_allclose(operations[op], actual[key], atol=1e-12)
    assert not any("step_" in k for k in result["buffer_shapes"])
    assert_references(result)


@pytest.mark.parametrize("fault", ["few", "empty", "many", "bool", "negative", "symbol", "tuple", "rows", "elements", "work", "basis", "rank", "batch", "sequence", "mode", "wrong_steps", "extra_parameter", "period", "huge_period", "rollout_elements", "rollout_work", "rollout_control"])
def test_invalid_dimensions_and_existing_budgets(fault):
    body = request(training_trajectory_steps=[6, 7])
    dims = body["task_dimensions"]
    if fault in {"few", "empty", "many", "bool", "negative", "symbol", "tuple", "rows"}:
        dims["training_trajectory_steps"] = {"few": [1], "empty": [], "many": [1] * 129, "bool": [True],
            "negative": [-1], "symbol": ["T"], "tuple": (6, 7), "rows": [10000, 1]}[fault]
    elif fault == "elements":
        dims.update(states=2048, training_trajectory_steps=[1000])
    elif fault == "work":
        dims.update(states=128, pod_modes=100, training_trajectory_steps=[2000])
    elif fault == "basis":
        dims.update(states=2048, pod_modes=256, training_trajectory_steps=[259])
    elif fault == "rank":
        dims["pod_modes"] = "R"
    elif fault == "batch":
        dims["batch"] = "B"
    elif fault == "sequence":
        dims["sequence_length"] = 3
    elif fault == "mode":
        body["mode"] = "step"
    elif fault == "wrong_steps":
        dims["trajectory_steps"] = 3
    elif fault == "extra_parameter":
        body["parameters"]["n_modes"] = 2
    elif fault in {"period", "huge_period"}:
        body["parameters"]["sample_period_seconds"] = True if fault == "period" else 10**400
    else:
        body = request("rollout", trajectory_steps=10000)
        dims = body["task_dimensions"]
        if fault == "rollout_elements":
            dims.update(states=2048)
        elif fault == "rollout_work":
            dims.update(states=100, pod_modes=100, trajectory_steps=5000)
        else:
            dims.update(inputs=128)
    result = infer(body)
    assert not result["valid"] and result["shape_status"] == "unresolved" and result["parameter_count"] is None
    assert result["error_items"][0]["description_zh"] and not result["dispatch_authorized"]


def test_shared_cost_preserves_original_formula_and_no_cross_pairs():
    assert identification_fit_cost([2, 3], 3, 2, 2, 3) == dict(rows=5, width=5, input_elements=46, multiply_adds=280, basis_multiply_adds=12)
    assert identification_rollout_cost(4, 3, 2, 2, 3) == dict(return_elements=37, multiply_adds=104)


def test_dimension_success_does_not_claim_identifiability():
    basis, mean, trajectories = data((6,))
    trajectories[0]["controls"][:] = 0
    result = infer(request(training_trajectory_steps=[6]))
    assert result["valid"] and any("激励" in line for line in result["limitations"])
    with pytest.raises(ValueError, match="激励不足"):
        identify_pod_dynamics(basis, mean, trajectories, sample_period_seconds=.25)


@pytest.mark.parametrize("key,value", [("states", 0), ("states", 2049), ("pod_modes", 4), ("pod_modes", True),
    ("inputs", 0), ("inputs", 129), ("outputs", 513), ("trajectory_steps", True), ("trajectory_steps", 0),
    ("trajectory_steps", 10001), ("trajectory_steps", "T")])
def test_strict_dimensions(key, value):
    body = request("rollout", trajectory_steps=4)
    body["task_dimensions"][key] = value
    assert not infer(body)["valid"]


@pytest.mark.parametrize("period", [0, -1, float("inf"), float("nan"), "0.1"])
def test_period_rejected_without_digest_exception(period):
    body = request("rollout", trajectory_steps=4)
    body["parameters"]["sample_period_seconds"] = period
    result = infer(body)
    assert not result["valid"] and result["error_items"][0]["field"] == "parameters.sample_period_seconds"


def test_128_trajectory_report_is_bounded_without_array_allocation():
    result = infer(request(training_trajectory_steps=[1] * 128))
    assert result["valid"] and len(result["layers"]) < 1000
    assert len(result["input_shapes"]) == 514
    assert next(row for row in result["layers"] if row["operation"] == "FullRankLeastSquares")["input_shape"] == [128, 5]
    assert_references(result)


@pytest.mark.parametrize("filename", ["pod_identify_shape_request.json", "pod_identification_rollout_shape_request.json"])
def test_published_examples(filename):
    body = json.loads((Path(__file__).parents[2] / "examples/api_integration" / filename).read_text(encoding="utf-8"))
    assert infer(body)["valid"]
