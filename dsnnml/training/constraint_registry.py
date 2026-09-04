"""Architecture-aware construction of training-time physics constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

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
    equations: list[str] = field(default_factory=list)
    training_constraints: list[PhysicalConstraint] = field(default_factory=list)
    diagnostic_constraints: list[PhysicalConstraint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    weight: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.training_constraints and self.weight > 0.0)

    def penalty(
        self,
        y_pred: torch.Tensor,
        x: torch.Tensor | None,
        model: torch.nn.Module | None,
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
        x: torch.Tensor | None,
        model: torch.nn.Module | None,
    ) -> dict[str, float]:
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
    input_variables: list[str],
    output_variables: list[str],
) -> ConstraintBundle:
    if _disabled(pinn):
        return ConstraintBundle()

    equations = list(dict.fromkeys(pinn.equations))
    bundle = ConstraintBundle(
        equations=equations,
        weight=float(getattr(pinn, "lambda_pde", 0.1)),
    )

    def in_idx(name: str) -> int | None:
        return input_variables.index(name) if name in input_variables else None

    def out_idx(name: str) -> int | None:
        return output_variables.index(name) if name in output_variables else None

    for equation in equations:
        constraint: PhysicalConstraint | None = None
        if equation == "temperature_bound":
            t4, t3 = out_idx("T4"), in_idx("T3")
            if t4 is not None and t3 is not None:
                constraint = TemperatureBoundConstraint(T4_idx=t4, T3_idx=t3)
        elif equation == "thrust_monotonicity":
            thrust, fuel = out_idx("F"), in_idx("Wf")
            if thrust is not None and fuel is not None:
                constraint = ThrustMonotonicityConstraint(
                    F_idx=thrust, Wf_idx=fuel
                )
        elif equation == "mass_conservation":
            fuel = in_idx("Wf")
            if fuel is not None:
                constraint = MassConservationConstraint(Wf_idx=fuel)
        elif equation == "sfc_consistency":
            thrust, sfc, fuel = out_idx("F"), out_idx("SFC"), in_idx("Wf")
            if thrust is not None and sfc is not None and fuel is not None:
                constraint = SFCConsistencyConstraint(
                    F_idx=thrust, SFC_idx=sfc, Wf_idx=fuel
                )
        elif equation == "energy_conservation":
            t4, t3, fuel = out_idx("T4"), in_idx("T3"), in_idx("Wf")
            if t4 is not None and t3 is not None:
                constraint = EnergyBalanceConstraint(
                    T4_idx=t4,
                    T3_idx=t3,
                    Wf_idx=fuel if fuel is not None else 2,
                    W_air_idx=in_idx("W_air"),
                )
        else:
            bundle.warnings.append(
                f"equation '{equation}' is not supported for a blackbox network"
            )
            continue

        if constraint is None:
            bundle.warnings.append(
                f"equation '{equation}' is missing required input/output variables"
            )
            continue
        bundle.training_constraints.append(constraint)
        bundle.diagnostic_constraints.append(constraint)

    return bundle


def build_field_constraints(
    pinn: Any,
    *,
    n_rings: int,
    n_sectors: int,
    device: str | torch.device,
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
        constraint: PhysicalConstraint | None = None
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
