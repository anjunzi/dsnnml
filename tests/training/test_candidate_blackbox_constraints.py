"""Pure CPU residual checks: no trainer, files, network, or optimizer steps."""

import pytest
import torch

from dsnnml.training.config import PINNTrainConfig
from dsnnml.training.constraint_registry import (
    blackbox_constraint_details,
    build_blackbox_constraints,
    build_candidate_blackbox_constraints,
)


def build(equations, weight=0.1, inputs=None, outputs=None, enabled=True):
    return build_candidate_blackbox_constraints(
        PINNTrainConfig(enabled=enabled, equations=equations, lambda_pde=weight),
        input_variables=inputs if inputs is not None else ["T3", "Wf", "W_air"],
        output_variables=outputs if outputs is not None else ["T4", "F", "SFC"],
    )


@pytest.mark.parametrize("equation", [
    "temperature_bound", "thrust_monotonicity", "sfc_consistency", "energy_conservation",
])
def test_each_training_rule_reaches_predictions(equation):
    bundle = build([equation])
    x = torch.tensor([[[300., 1., 20.]], [[310., 2., 20.]]])
    y = torch.tensor([[[320., 3., 1.]], [[330., 2., 1.]]], requires_grad=True)
    loss = bundle.weight * bundle.penalty(y, x, None)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum() > 0
    assert not bundle.warnings


def test_mass_is_diagnostic_not_an_output_training_rule():
    bundle = build(["mass_conservation", "temperature_bound"])
    assert bundle.equations == ["mass_conservation", "temperature_bound"]
    assert [item.name for item in bundle.training_constraints] == ["temperature_bound"]
    assert [item.name for item in bundle.diagnostic_constraints] == bundle.equations
    x = torch.tensor([[[300., -2., 20.]]])
    y = torch.tensor([[[320., 3., 1.]]], requires_grad=True)
    assert bundle.diagnostics(y, x, None)["mass_conservation"] == 2
    assert bundle.penalty(y, x, None).item() == 30
    details = blackbox_constraint_details(bundle)
    assert details[0]["formulation"] == "input_fuel_nonnegative"
    assert not details[0]["included_in_training_penalty"]
    assert not details[0]["depends_on_predictions"]
    assert details[1]["formulation"] == "temperature_margin"
    assert details[1]["included_in_training_penalty"] and details[1]["depends_on_predictions"]


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), True, "0.1", None, 10 ** 500])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError, match="finite positive"):
        build(["temperature_bound"], weight=weight)


@pytest.mark.parametrize("equations", [[], ["unknown"], ["mass_conservation"],
                                            ["temperature_bound", "temperature_bound"],
                                            [None], "temperature_bound"])
def test_invalid_or_input_only_rules_rejected(equations):
    with pytest.raises(ValueError):
        build(equations)


@pytest.mark.parametrize("inputs,outputs", [
    (["Wf"], ["T4"]), (["T3"], ["F"]), (["T3", "T3"], ["T4"]),
    ([], ["T4"]), (["T3"], []), (["T3"], ["T4", "T4"]),
])
def test_missing_or_ambiguous_variables_rejected(inputs, outputs):
    with pytest.raises(ValueError):
        build(["temperature_bound"], inputs=inputs, outputs=outputs)


def test_strict_energy_never_uses_unnamed_fuel_fallback():
    with pytest.raises(ValueError, match="named Wf"):
        build(["energy_conservation"], inputs=["T3", "W_air", "other"])
    assert build(["energy_conservation"], inputs=["T3"]).enabled


def test_disabled_physics_rejected():
    with pytest.raises(ValueError, match="enabled"):
        build(["temperature_bound"], enabled=False)


def test_ordinary_training_keeps_its_existing_permissive_contract():
    bundle = build_blackbox_constraints(
        PINNTrainConfig(enabled=True, equations=["mass_conservation", "unknown"]),
        input_variables=["Wf"], output_variables=["F"],
    )
    assert bundle.enabled and bundle.warnings
    assert [item.name for item in bundle.training_constraints] == ["mass_conservation"]
