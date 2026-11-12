"""Custom fixed-physics CPU lifecycle; every fit uses at most two epochs."""

import pytest
import torch

from tests.service import test_lstm_batch_api as ordinary
from tests.service import test_lstm_batch_lifecycle as lifecycle
from tests.service import test_lstm_candidate_batch as candidate
from tests.service import test_lstm_physics_rules_api as rules
from tests.service.test_lstm_custom_physics_api import assert_snapshots, request


@pytest.mark.parametrize("failure", ["batch", "export"])
def test_custom_physics_ordinary_reopen(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(ordinary, "physics_request", request)
    ordinary.test_batch_and_delivery_failure_restore_after_service_reopen(tmp_path, monkeypatch, "physics", failure)
    assert_snapshots(tmp_path)


def test_custom_physics_candidate_reopen_matches_continuous(tmp_path, monkeypatch):
    monkeypatch.setattr(candidate, "physics_request", request)
    candidate.test_candidate_first_batch_retry_matches_continuous_candidate(tmp_path, monkeypatch, "physics")
    assert_snapshots(tmp_path)


@pytest.mark.parametrize("is_candidate", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt"])
def test_custom_physics_batch_lifecycle(tmp_path, monkeypatch, is_candidate, mode):
    monkeypatch.setattr(lifecycle, "physics_request", request)
    lifecycle.test_batch_lifecycle_refuses_invalid_continuation(tmp_path, monkeypatch, "physics", is_candidate, mode)


@pytest.mark.parametrize("case,formulation", [
    ("thrust_monotonicity", "batch_final_step_monotonicity"),
    ("sfc_consistency", "relative_sfc_balance"),
    ("energy_band", "implied_fuel_air_ratio_band"),
    ("energy_strict", "relative_energy_balance"),
])
def test_custom_physics_other_fixed_rules(tmp_path, monkeypatch, case, formulation):
    monkeypatch.setattr(rules, "request", request)
    rules.test_rule_parent_preview_candidate_and_delivery(tmp_path, case, formulation)
    paths = list((tmp_path / "jobs").glob("*/lstm/lstm_blackbox.pt"))
    assert len(paths) == 2
    for path in paths:
        snapshot = torch.load(path, weights_only=True)
        config = snapshot["model_config"]
        assert config["component_definition"]["architecture"]["hidden_dims"] == [8, 4]
        assert config["component_definition"]["architecture"]["dropout"] == .3
        assert snapshot["preprocessing"]["pinn_enabled"]
