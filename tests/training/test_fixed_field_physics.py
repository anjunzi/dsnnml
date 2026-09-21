import copy
import hashlib

import pytest
import torch

from dsnnml.models.gnn_topology import build_annulus_graph
from dsnnml.training.distortion_data import area_weights
from dsnnml.training.fixed_field_physics import FixedFieldPhysics

SPEC = {"enabled": True, "equations": ["mass_conservation", "momentum_conservation"], "lambda_pde": .2}


def policy(spec=None, **kwargs):
    return FixedFieldPhysics(SPEC if spec is None else spec, **{"n_rings": 2, "n_sectors": 4, "n_vars": 1, **kwargs})


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_exact_operator_manifest_and_differentiable_existing_residuals(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rng = torch.get_rng_state().clone()
    rules = policy()
    fields = torch.arange(24, dtype=torch.float32, device=device).reshape(3, 8).requires_grad_()
    before = fields.detach().clone()
    weights = area_weights(2, 4)
    weights = weights / weights.sum()
    adjacency = build_annulus_graph(2, 4).adjacency
    def digest(value):
        return hashlib.sha256(value.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    assert rules.manifest["operators"] == {"area_weights_sha256": digest(weights), "adjacency_sha256": digest(adjacency)}
    actual = rules.loss(fields)
    weights, adjacency = weights.to(device), adjacency.to(device)
    mass = ((fields * weights).sum(dim=-1) ** 2).mean()
    smoothness = (((fields - fields @ adjacency.T) ** 2) * weights).sum(dim=-1).mean()
    assert torch.equal(actual.residuals["mass_conservation"], mass)
    assert torch.equal(actual.residuals["momentum_conservation"], smoothness)
    assert torch.equal(actual.weighted, .2 * (mass + smoothness))
    expected_gradient = torch.autograd.grad(.2 * (mass + smoothness), fields, retain_graph=True)[0]
    actual.weighted.backward()
    assert torch.equal(fields.grad, expected_gradient) and torch.isfinite(fields.grad).all() and fields.grad.abs().sum() > 0
    assert torch.equal(before, fields) and torch.equal(rng, torch.get_rng_state())


def test_fixed_policy_and_saved_manifest_are_not_mutable_or_implicitly_migrated():
    spec = copy.deepcopy(SPEC)
    rules = policy(spec)
    original = rules.manifest
    spec["equations"].reverse()
    detached = rules.manifest
    detached["equations"].clear()
    assert rules.manifest == original
    rules.validate_manifest(original)
    for changed in ({}, None, {**original, "lambda_pde": .3}, {**original, "n_sectors": 8},
                    {**original, "contract_id": "other"}, {**original, "operators": {}},
                    {**original, "extra": True}, {**original, "lambda_pde": float("nan")}):
        with pytest.raises(ValueError, match="field physics contract"):
            rules.validate_manifest(changed)


@pytest.mark.parametrize("changed", [
    {"enabled": False}, {"enabled": 1}, {"weight_strategy": "gradnorm"}, {"weight_strategy": "learnable"},
    {"equations": []}, {"equations": "mass_conservation"}, {"equations": ["unknown"]},
    {"equations": ["mass_conservation", "mass_conservation"]},
    {"equations": ["momentum_conservation", "momentum_smoothness"]}, {"equations": [" mass_conservation"]},
    {"lambda_pde": True}, {"lambda_pde": 0}, {"lambda_pde": -1}, {"lambda_pde": float("nan")},
    {"lambda_pde": float("inf")}, {"unexpected": 1},
    {"lambda_pde": 10**1000},
])
def test_unsupported_rules_fail_closed(changed):
    with pytest.raises(ValueError):
        policy({**SPEC, **changed})


@pytest.mark.parametrize("changed", [{"n_vars": 2}, {"n_vars": True}, {"n_rings": 0}, {"n_rings": 2.},
                                      {"n_sectors": 2049}, {"n_rings": 64, "n_sectors": 64}])
def test_only_bounded_scalar_topologies(changed):
    with pytest.raises(ValueError, match="topology"):
        policy(**changed)


def test_alias_is_explicit_but_same_residual_not_two_terms():
    rules = policy({**SPEC, "equations": ["momentum_smoothness"]})
    assert rules.manifest["equations"] == ["momentum_smoothness"]
    assert rules.manifest["residual_names"] == ["momentum_conservation"]
    assert set(rules.loss(torch.ones(2, 8)).residuals) == {"momentum_conservation"}
    assert rules.loss(torch.ones(2, 8)).weighted == 0
    assert policy().loss(torch.ones(2, 8)).weighted == pytest.approx(.2)


@pytest.mark.parametrize("fields", [torch.zeros(0, 8), torch.zeros(1025, 8), torch.zeros(2, 16), torch.zeros(2, 8, 1),
                                    torch.zeros(2, 8, dtype=torch.float64), torch.zeros(2, 8, dtype=torch.int64),
                                    torch.full((2, 8), float("nan")), torch.full((2, 8), float("inf")),
                                    torch.full((2, 8), 1e30)])
def test_invalid_or_overflowing_fields_rejected(fields):
    with pytest.raises(ValueError):
        policy().loss(fields)


def test_batch_weighted_reduction_matches_full_batch():
    rules = policy()
    fields = torch.arange(40, dtype=torch.float32).reshape(5, 8) / 10
    full = rules.loss(fields)
    pieces = [rules.loss(fields[start:start + 2]) for start in range(0, 5, 2)]
    for key in full.residuals:
        actual = sum(part.residuals[key] * count for part, count in zip(pieces, (2, 2, 1))) / 5
        assert actual == pytest.approx(float(full.residuals[key]), rel=1e-6)
    weighted = sum(part.weighted * count for part, count in zip(pieces, (2, 2, 1))) / 5
    assert weighted == pytest.approx(float(full.weighted), rel=1e-6)
