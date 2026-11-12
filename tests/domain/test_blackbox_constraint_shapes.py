"""Static blackbox rule arithmetic agrees with the actual CPU factories."""

import copy
import json
import subprocess
import sys

import pytest

from dsnnml.domain.blackbox_constraint_shapes import blackbox_constraint_shapes
from dsnnml.domain.blackbox_rules import blackbox_rule_bindings
from dsnnml.domain.shape_operations import ShapeError

RULES = ["temperature_bound", "thrust_monotonicity", "mass_conservation", "sfc_consistency", "energy_conservation"]


def replay(report, inputs, predictions):
    import torch

    values = {"input_shapes.inputs": inputs, "input_shapes.predictions": predictions,
              **{"buffer_shapes." + key: value for key, value in report["constants"].items()}}
    batch, time = inputs.shape[:2]

    def shape(value):
        return list(value.shape) if isinstance(value, torch.Tensor) else []

    def concrete(axes):
        return [{"B": batch, "T": time, "B-1": batch - 1}.get(axis, axis) for axis in axes]

    for layer in report["layers"]:
        ref = f"layers[{layer['index']}].output_shape"
        condition = report["layer_conditions"].get(ref)
        if condition == "B < 2" and batch >= 2 or condition == "B >= 2" and batch < 2:
            continue
        operation = layer["operation"]
        if operation == "SelectBatchBranch":
            chosen = layer["input_source"] if batch >= 2 else layer["side_input_sources"]["right"]
            values[ref] = values[chosen]
            continue
        source = values.get(layer["input_source"])
        side = {key: values[value] for key, value in layer["side_input_sources"].items()}
        assert shape(source) == concrete(layer["input_shape"])
        assert {k: shape(v) for k, v in side.items()} == {k: concrete(v) for k, v in layer["side_input_shapes"].items()}
        if operation.startswith(("SelectVariable.", "SelectLastVariable.")):
            key = operation.split(".", 1)[1]
            column = report["variable_bindings"][layer["call_group"]][key]["index"]
            result = source[:, -1, column] if operation.startswith("SelectLast") else source[..., column]
        elif operation == "Add":
            result = source + side["right"]
        elif operation == "Subtract":
            result = source - side["right"]
        elif operation == "Multiply":
            result = source * side["right"]
        elif operation == "Divide":
            result = source / side["right"]
        elif operation == "Negate":
            result = -source
        elif operation == "Abs":
            result = source.abs()
        elif operation == "ReLU":
            result = torch.relu(source)
        elif operation == "MeanAll":
            result = source.mean()
        elif operation == "NewScalarZero":
            result = torch.tensor(0., device=predictions.device)
        elif operation == "Argsort":
            result = torch.argsort(source)
        elif operation == "Gather":
            result = source[side["right"]]
        elif operation == "SliceAllButLast":
            result = source[:-1]
        elif operation == "SliceAllButFirst":
            result = source[1:]
        elif operation == "Stack":
            result = torch.stack([source, *side.values()])
        elif operation == "Sum":
            result = source.sum()
        else:
            pytest.fail(operation)
        assert shape(result) == concrete(layer["output_shape"])
        if isinstance(result, torch.Tensor):
            assert str(result.dtype) == "torch." + layer["output_dtype"]
        assert layer["parameter_count"] == 0
        values[ref] = result
    return ({k: values[v] for k, v in report["diagnostic_sources"].items()},
            {k: values[v] for k, v in report["training_sources"].items()})


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("air", [False, True])
@pytest.mark.parametrize("batch,time,symbolic", [(1, 1, False), (3, 2, False), (1, 3, True), (4, 1, True)])
def test_all_residual_shapes_values_gradients_and_conditional_execution(strict, air, batch, time, symbolic):
    import torch

    from dsnnml.training.config import PINNTrainConfig
    from dsnnml.training.constraint_registry import (
        build_blackbox_constraints,
        build_candidate_blackbox_constraints,
    )

    # Reordered axes deliberately differ from constructor positional defaults.
    inputs = ["Wf", "unused", "T3"] + (["W_air"] if air else [])
    outputs = ["SFC", "T4", "unused", "F"]
    args = dict(equations=RULES, input_variables=inputs, output_variables=outputs,
                batch="B" if symbolic else batch, sequence_length="T" if symbolic else time, weight=.3, strict=strict)
    before = copy.deepcopy(args)
    report = blackbox_constraint_shapes(**args)
    assert args == before and report["parameter_count"] == 0
    x = torch.zeros(batch, time, len(inputs))
    x[..., 0] = torch.arange(batch * time).reshape(batch, time) * .2 - .4
    x[..., 2] = 300 + torch.arange(time)
    if air:
        x[..., 3] = 20
    y = torch.zeros(batch, time, len(outputs))
    y[..., 0] = .4
    y[..., 1] = 320
    y[..., 3] = torch.arange(batch * time).reshape(batch, time).neg() + 2
    x.requires_grad_(True)
    y.requires_grad_(True)
    builder = build_candidate_blackbox_constraints if strict else build_blackbox_constraints
    bundle = builder(PINNTrainConfig(enabled=True, equations=RULES, lambda_pde=.3), input_variables=inputs, output_variables=outputs)
    actual = {rule.name: rule.residual(y, x, None) for rule in bundle.diagnostic_constraints}
    explained, training = replay(report, x, y)
    assert list(explained) == list(actual) == report["resolved_equations"]
    assert report["training_equations"] == [rule.name for rule in bundle.training_constraints]
    for name in actual:
        torch.testing.assert_close(explained[name], actual[name], rtol=0, atol=0)
        if actual[name].requires_grad:
            a = torch.autograd.grad(actual[name], (x, y), retain_graph=True, allow_unused=True)
            b = torch.autograd.grad(explained[name], (x, y), retain_graph=True, allow_unused=True)
            for left, right in zip(a, b):
                if left is None:
                    assert right is None
                else:
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(training["weighted"], .3 * bundle.penalty(y, x, None), rtol=0, atol=0)
    if batch == 1 and not symbolic:
        assert not any(layer["operation"] == "Argsort" for layer in report["layers"])
    if symbolic:
        assert set(report["layer_conditions"].values()) == {"B < 2", "B >= 2"}


@pytest.mark.parametrize("weight", [0, .1])
def test_ordinary_skips_are_explicit_and_empty_disabled_penalty_is_not_invented(weight):
    report = blackbox_constraint_shapes(["unknown", "temperature_bound", "mass_conservation", "mass_conservation"],
        ["Wf"], ["F"], batch=2, sequence_length=2, weight=weight)
    assert report["resolved_equations"] == ["mass_conservation"]
    assert len(report["warnings"]) == 2
    assert report["training_equations"] == ["mass_conservation"]
    assert report["penalty_enabled"] == (weight > 0)
    assert bool(report["training_sources"]) == (weight > 0)
    empty = blackbox_constraint_shapes(["unknown"], ["Wf"], ["F"])
    assert empty["layers"] == [] and not empty["penalty_enabled"]


def test_original_energy_fallback_is_disclosed_and_out_of_bounds_rejected():
    report = blackbox_constraint_shapes(["energy_conservation"], ["T3", "W_air", "not_fuel"], ["T4"])
    assert report["variable_bindings"]["energy_conservation"]["inputs.Wf"] == dict(index=2, variable_name="not_fuel")
    with pytest.raises(ShapeError, match="越过"):
        blackbox_constraint_shapes(["energy_conservation"], ["T3", "W_air"], ["T4"])
    with pytest.raises(ShapeError, match="named Wf"):
        blackbox_constraint_shapes(["energy_conservation"], ["T3", "W_air", "not_fuel"], ["T4"], strict=True)


@pytest.mark.parametrize("field,value", [("weight", -1), ("weight", True), ("weight", float("inf")),
    ("weight", 10 ** 500), ("strict", 1), ("batch", True), ("sequence_length", 0),
    ("input_variables", ["T3", "T3"]), ("equations", [" temperature_bound"]), ("equations", ["unknown"] * 129)])
def test_static_input_errors_are_bounded(field, value):
    args = dict(equations=["temperature_bound"], input_variables=["T3"], output_variables=["T4"])
    args[field] = value
    with pytest.raises(ShapeError):
        blackbox_constraint_shapes(**args)


@pytest.mark.parametrize("equations", [["unknown"], ["mass_conservation"], ["temperature_bound"] * 2, []])
def test_strict_never_silently_drops_or_trains_input_only(equations):
    with pytest.raises(ShapeError):
        blackbox_constraint_shapes(equations, ["T3", "Wf"], ["T4"], strict=True)


@pytest.mark.parametrize("inputs,outputs", [(["Wf"], ["F"]), (["T3"], ["T4"]),
    (["W_air", "T3", "other"], ["F", "T4", "SFC"]), (["Wf", "T3", "W_air"], ["T4", "SFC", "F"])])
def test_factory_bindings_keep_constructor_defaults(inputs, outputs):
    from dsnnml.training.config import PINNTrainConfig
    from dsnnml.training.constraint_registry import build_blackbox_constraints

    names = RULES + ["unknown", "temperature_bound"]
    bindings, warnings = blackbox_rule_bindings(names, inputs, outputs)
    bundle = build_blackbox_constraints(PINNTrainConfig(enabled=True, equations=names),
                                       input_variables=inputs, output_variables=outputs)
    assert warnings == bundle.warnings
    assert [b["equation"] for b in bindings] == [c.name for c in bundle.training_constraints]
    for binding, constraint in zip(bindings, bundle.training_constraints):
        for key, value in binding["kwargs"].items():
            assert getattr(constraint, key) == value
        assert getattr(constraint, "eps", 1e-6) == 1e-6
        assert getattr(constraint, "log_space", False) is False
        for key, value in dict(margin_K=50., cp=1100., lhv=42.8e6, eta_b=.98, far_min=.005, far_max=.04).items():
            assert getattr(constraint, key, value) == value


def test_shape_is_pure_without_numeric_library_imports():
    code = '''
import builtins, json
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'numpy', 'scipy'}:
        raise ModuleNotFoundError(name=name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from dsnnml.domain.blackbox_constraint_shapes import blackbox_constraint_shapes
r = blackbox_constraint_shapes(['temperature_bound', 'thrust_monotonicity'], ['T3','Wf'], ['T4','F'])
print(json.dumps({'count':len(r['layers']), 'parameters':r['parameter_count']}))
assert not {'torch','numpy','scipy'} & set(__import__('sys').modules)
'''
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["count"] > 10 and report["parameters"] == 0
