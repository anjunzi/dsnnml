"""Internal strict scalar-field regularization; does not enable PINN candidates.

Reuses the existing residual implementations. The manifest identifies their
discretization, not physical data provenance, historical eligibility or PDE truth.
Callers must separately validate the parent recipe/snapshot and field semantics.
"""

import copy
import hashlib
import json
import math
from dataclasses import dataclass

import torch

from dsnnml.models.gnn_topology import build_annulus_graph
from dsnnml.models.pinn_framework import (
    DistortionMassConservationConstraint,
    DistortionMomentumSmoothnessConstraint,
)
from dsnnml.training.distortion_data import area_weights

CONTRACT = "annulus-scalar-distortion-regularization-v1"
_NAMES = {"mass_conservation": "mass_conservation", "momentum_conservation": "momentum_conservation",
          "momentum_smoothness": "momentum_conservation"}


@dataclass(frozen=True)
class FieldPhysicsLoss:
    unweighted: torch.Tensor
    weighted: torch.Tensor
    residuals: dict


class FixedFieldPhysics:
    """Small interface: immutable descriptive manifest and differentiable loss.

    Only enabled fixed-positive-weight rules are accepted. Unknown or semantically
    duplicated equations fail closed instead of silently removing loss terms.
    Dense operators are limited to 2048 nodes, not a process/GPU memory guarantee.
    """

    def __init__(self, physics, *, n_rings, n_sectors, n_vars):
        if (not isinstance(physics, dict) or not {"enabled", "equations", "lambda_pde"} <= set(physics)
                or set(physics) - {"enabled", "equations", "lambda_pde", "weight_strategy"}
                or physics["enabled"] is not True or physics.get("weight_strategy", "fixed") != "fixed"):
            raise ValueError("fixed field physics requires enabled fixed-weight rules")
        equations, weight = physics["equations"], physics["lambda_pde"]
        if (not isinstance(equations, list) or not equations or len(equations) > 2
                or any(not isinstance(name, str) or name not in _NAMES for name in equations)
                or len({_NAMES[name] for name in equations}) != len(equations)):
            raise ValueError("unsupported or duplicate fixed field equations")
        try:
            valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight > 0
        except OverflowError:
            valid_weight = False
        if not valid_weight:
            raise ValueError("fixed field physics requires a finite positive weight")
        if (any(type(value) is not int or value < 1 for value in (n_rings, n_sectors, n_vars))
                or n_vars != 1 or n_rings * n_sectors > 2048):
            raise ValueError("fixed field physics requires a bounded scalar annulus topology")
        self._width = n_rings * n_sectors
        self._weight = float(weight)
        # Hash the exact normalized operators used by the existing residuals.
        with torch.device("cpu"):
            raw_weights = area_weights(n_rings, n_sectors).float()
            weights = raw_weights / raw_weights.sum()
            adjacency = build_annulus_graph(n_rings, n_sectors).adjacency.float()
        def digest(value):
            return hashlib.sha256(value.numpy().astype("<f4", copy=False).tobytes(order="C")).hexdigest()
        names = [_NAMES[name] for name in equations]
        self._manifest = {
            "contract_id": CONTRACT, "field_semantics": "scalar_deviation_field",
            "n_rings": n_rings, "n_sectors": n_sectors, "n_vars": 1,
            "node_order": "ring-major-sector-minor", "equations": list(equations), "residual_names": names,
            "lambda_pde": self._weight, "weight_strategy": "fixed", "batch_reduction": "sample_mean",
            "operators": {"area_weights_sha256": digest(weights), "adjacency_sha256": digest(adjacency)},
            "residual_definitions": {
                name: "squared_area_weighted_net_deviation" if name == "mass_conservation"
                else "area_weighted_graph_laplacian_square" for name in names
            },
        }
        # Constructors normalize once on CPU; residuals transfer these fixed
        # constants to the field device. Do not normalize a second time on GPU.
        self._constraints = tuple(
            DistortionMassConservationConstraint(raw_weights) if name == "mass_conservation"
            else DistortionMomentumSmoothnessConstraint(adjacency, raw_weights) for name in names
        )

    @property
    def manifest(self):
        return copy.deepcopy(self._manifest)

    @classmethod
    def from_manifest(cls, saved, *, n_rings, n_sectors, n_vars):
        """Restore exact rule meaning; the caller authenticates its source."""
        if not isinstance(saved, dict):
            raise ValueError("invalid saved field physics contract")
        rules = cls(
            {"enabled": True, "equations": saved.get("equations"),
             "lambda_pde": saved.get("lambda_pde"), "weight_strategy": saved.get("weight_strategy")},
            n_rings=n_rings, n_sectors=n_sectors, n_vars=n_vars,
        )
        rules.validate_manifest(saved)
        return rules

    def validate_manifest(self, saved):
        """Check explicit saved evidence; never infer missing historical rules."""
        try:
            actual = json.dumps(saved, sort_keys=True, allow_nan=False)
            expected = json.dumps(self._manifest, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("invalid saved field physics contract") from exc
        if actual != expected:
            raise ValueError("saved field physics contract does not match current rules")

    def loss(self, fields):
        """One already-computed field batch in, finite differentiable losses out.

        No model forward, optimizer update, normalization, POD fit or RNG use.
        The caller combines this with supervision from the same prediction.
        """
        if (not isinstance(fields, torch.Tensor) or fields.layout != torch.strided or fields.dtype != torch.float32
                or fields.device.type not in {"cpu", "cuda"} or fields.ndim != 2
                or not 1 <= fields.shape[0] <= 1024 or fields.shape[1] != self._width or not torch.isfinite(fields).all()):
            raise ValueError("field physics requires a finite float32 scalar field batch")
        residuals = {constraint.name: constraint.residual(fields, None, None) for constraint in self._constraints}
        unweighted = torch.stack(list(residuals.values())).sum()
        weighted = unweighted * self._weight
        if not torch.isfinite(unweighted) or not torch.isfinite(weighted):
            raise ValueError("nonfinite field physics loss")
        return FieldPhysicsLoss(unweighted, weighted, residuals)
