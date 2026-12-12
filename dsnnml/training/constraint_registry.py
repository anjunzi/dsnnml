"""Architecture-aware construction of training-time physics constraints."""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import Any

import torch

from dsnnml.domain.blackbox_rules import blackbox_rule_bindings, candidate_blackbox_rule_plan
from dsnnml.models.pinn_framework import (
    DistortionMassConservationConstraint,
    DistortionMomentumSmoothnessConstraint,
    EnergyBalanceConstraint,
    MassConservationConstraint,
    PhysicalConstraint,
    SFCConsistencyConstraint,
    TemperatureBoundConstraint,
    ThrustMonotonicityConstraint,
)


@dataclass
class ConstraintBundle:
    equations: _typing.List[str] = field(default_factory=list)
    training_constraints: _typing.List[PhysicalConstraint] = field(default_factory=list)
    diagnostic_constraints: _typing.List[PhysicalConstraint] = field(default_factory=list)
    warnings: _typing.List[str] = field(default_factory=list)
    weight: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.training_constraints and self.weight > 0.0)

    def penalty(
        self,
        y_pred: torch.Tensor,
        x: _typing.Union[torch.Tensor, None],
        model: _typing.Union[torch.nn.Module, None],
    ) -> torch.Tensor:
        if not self.training_constraints:
            return y_pred.new_zeros(())
        residuals = [
            constraint.residual(y_pred, x, model)
            for constraint in self.training_constraints
        ]
        return torch.stack(residuals).sum()

    def diagnostics(
        self,
        y_pred: torch.Tensor,
        x: _typing.Union[torch.Tensor, None],
        model: _typing.Union[torch.nn.Module, None],
    ) -> _typing.Dict[str, float]:
        return {
            constraint.name: float(constraint.residual(y_pred, x, model).item())
            for constraint in self.diagnostic_constraints
        }


def _disabled(pinn: Any) -> bool:
    return bool(
        pinn is None
        or not getattr(pinn, "enabled", False)
        or not getattr(pinn, "equations", None)
    )


def build_blackbox_constraints(
    pinn: Any,
    *,
    input_variables: _typing.List[str],
    output_variables: _typing.List[str],
) -> ConstraintBundle:
    if _disabled(pinn):
        return ConstraintBundle()

    equations = list(dict.fromkeys(pinn.equations))
    bundle = ConstraintBundle(
        equations=equations,
        weight=float(getattr(pinn, "lambda_pde", 0.1)),
    )

    bindings, warnings = blackbox_rule_bindings(equations, input_variables, output_variables)
    bundle.warnings.extend(warnings)
    factories = {
        "temperature_bound": TemperatureBoundConstraint,
        "thrust_monotonicity": ThrustMonotonicityConstraint,
        "mass_conservation": MassConservationConstraint,
        "sfc_consistency": SFCConsistencyConstraint,
        "energy_conservation": EnergyBalanceConstraint,
    }
    for binding in bindings:
        constraint = factories[binding["equation"]](**binding["kwargs"])
        bundle.training_constraints.append(constraint)
        bundle.diagnostic_constraints.append(constraint)

    return bundle


def build_candidate_blackbox_constraints(
    pinn: Any,
    *,
    input_variables: _typing.List[str],
    output_variables: _typing.List[str],
) -> ConstraintBundle:
    """Strict physics contract for prospective blackbox candidates.

    Unlike ordinary training, never silently skip a requested rule. Mass
    conservation currently checks inputs only, so it remains a diagnostic and
    must accompany a rule connected to predictions. This function does not
    grant parent eligibility or enable the HTTP candidate path.
    """
    if _disabled(pinn):
        raise ValueError("physics candidates require enabled, nonempty equations")
    equations = pinn.equations
    weight = getattr(pinn, "lambda_pde", None)
    _, training_names = candidate_blackbox_rule_plan(equations, weight, input_variables, output_variables)
    bundle = build_blackbox_constraints(
        pinn, input_variables=input_variables, output_variables=output_variables,
    )
    bundle.training_constraints = [
        constraint for constraint in bundle.training_constraints
        if constraint.name in training_names
    ]
    return bundle


def blackbox_constraint_details(bundle: ConstraintBundle) -> _typing.List[_typing.Dict[str, Any]]:
    """Describe resolved formulas, not the user's potentially ambiguous names."""
    descriptions = {
        "temperature_bound": ("temperature_margin", "检查T4相对T3的最小温升余量，默认50K；不是完整能量平衡。"),
        "thrust_monotonicity": ("batch_final_step_monotonicity", "训练按批内窗口末步燃油排序检查推力偏序；不足两个窗口时惩罚为零。测试诊断按完整测试窗集合计算，不等于训练批惩罚均值。"),
        "mass_conservation": ("input_fuel_nonnegative", "当前仅检查输入燃油流量非负，不依赖模型输出，不代表进出口质量守恒或模型物理精度。"),
        "sfc_consistency": ("relative_sfc_balance", "检查F乘SFC与Wf的相对偏差；仅适用定义一致的稳态或准定常数据，单位需一致。"),
    }
    result = []
    for constraint in bundle.diagnostic_constraints:
        if isinstance(constraint, EnergyBalanceConstraint):
            if constraint.W_air_idx is None:
                formulation, description = "implied_fuel_air_ratio_band", "由温升计算隐含油气比并检查默认物理范围；缺少空气流量，不是严格能量守恒等式。"
            else:
                formulation, description = "relative_energy_balance", "检查燃油热释放与空气焓升的相对平衡残差；使用默认热物性常数，需同单位的稳态或准定常数据。"
        else:
            formulation, description = descriptions[constraint.name]
        result.append({"equation": constraint.name, "formulation": formulation,
                       "included_in_training_penalty": constraint in bundle.training_constraints,
                       "depends_on_predictions": constraint.name != "mass_conservation",
                       "description_zh": description})
    return result


def build_field_constraints(
    pinn: Any,
    *,
    n_rings: int,
    n_sectors: int,
    device: _typing.Union[str, torch.device],
) -> ConstraintBundle:
    if _disabled(pinn):
        return ConstraintBundle()

    from dsnnml.models.gnn_topology import build_annulus_graph
    from dsnnml.training.distortion_data import area_weights

    equations = list(dict.fromkeys(pinn.equations))
    bundle = ConstraintBundle(
        equations=equations,
        weight=float(getattr(pinn, "lambda_pde", 0.1)),
    )
    weights = area_weights(n_rings, n_sectors).to(device)
    adjacency = build_annulus_graph(n_rings, n_sectors).adjacency.to(device)

    for equation in equations:
        constraint: _typing.Union[PhysicalConstraint, None] = None
        if equation == "mass_conservation":
            constraint = DistortionMassConservationConstraint(weights)
        elif equation in {"momentum_conservation", "momentum_smoothness"}:
            constraint = DistortionMomentumSmoothnessConstraint(adjacency, weights)
        else:
            bundle.warnings.append(
                f"equation '{equation}' is not supported for a field surrogate"
            )
        if constraint is not None:
            bundle.training_constraints.append(constraint)
            bundle.diagnostic_constraints.append(constraint)

    return bundle
