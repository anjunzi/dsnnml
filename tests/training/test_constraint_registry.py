import json
from pathlib import Path

import torch

from dsnnml.training.config import training_config_from_snapshot
from dsnnml.training.constraint_registry import (
    build_blackbox_constraints,
    build_field_constraints,
)

_ROOT = Path(__file__).parent.parent.parent


def _config(name):
    path = _ROOT / "tests/fixtures" / (Path(name).stem + "_training_snapshot.json")
    return training_config_from_snapshot(json.loads(path.read_text(encoding="utf-8")))


def test_blackbox_registry_resolves_equations_from_variable_names():
    cfg = _config("aero_performance.yaml")
    bundle = build_blackbox_constraints(
        cfg.model.pinn,
        input_variables=[v.name for v in cfg.model.primary.input_spec.variables],
        output_variables=[v.name for v in cfg.model.primary.output_spec.variables],
    )
    assert bundle.enabled
    assert {item.name for item in bundle.training_constraints} == {
        "mass_conservation",
        "energy_conservation",
    }


def test_blackbox_registry_reports_missing_variables():
    cfg = _config("aero_performance.yaml")
    cfg.model.pinn.equations = ["temperature_bound"]
    bundle = build_blackbox_constraints(
        cfg.model.pinn,
        input_variables=["Wf"],
        output_variables=["F"],
    )
    assert not bundle.training_constraints
    assert "missing required" in bundle.warnings[0]


def test_field_registry_builds_trainable_and_diagnostic_constraints():
    cfg = _config("distortion.yaml")
    bundle = build_field_constraints(
        cfg.model.pinn,
        n_rings=4,
        n_sectors=8,
        device="cpu",
    )
    assert bundle.enabled
    assert {item.name for item in bundle.training_constraints} == {
        "mass_conservation",
        "momentum_conservation",
    }
    field = torch.randn(3, 32)
    residuals = bundle.diagnostics(field, None, None)
    assert set(residuals) == {"mass_conservation", "momentum_conservation"}
