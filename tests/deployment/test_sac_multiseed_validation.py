import pytest

from scripts.run_sac_multiseed_validation import SEEDS, budget_gate


def test_all_seeds_must_beat_zero_with_margin_and_no_stops():
    rows = [dict(seed=seed, mean_return=-.8, safety_stops=0) for seed in SEEDS]
    assert budget_gate(rows, -1.)
    rows[-1]["mean_return"] = -.95
    assert not budget_gate(rows, -1.)
    rows[-1].update(mean_return=-.8, safety_stops=1)
    assert not budget_gate(rows, -1.)


def test_refuses_duplicate_seeds_and_invalid_metrics():
    rows = [dict(seed=seed, mean_return=-.8, safety_stops=0) for seed in SEEDS]
    with pytest.raises(ValueError, match="exactly once"):
        budget_gate([rows[0]] * len(SEEDS), -1.)
    rows[0]["mean_return"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        budget_gate(rows, -1.)
