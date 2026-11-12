"""Cooperative library budgets: deterministic scalar objectives, no training."""

import pytest

from dsnnml.training import hpo
from dsnnml.training.seeded_hpo import evaluate_seeded_candidates


@pytest.mark.parametrize("value", [0, -1, True, "1", float("nan"), float("inf")])
def test_invalid_budget_rejected_before_objective(value):
    with pytest.raises(ValueError, match="timeout_seconds"):
        hpo.optimize(lambda _: pytest.fail("objective called"), {"x": ("int", 1, 2)}, timeout_seconds=value)


def test_expired_objective_is_not_ranked_and_next_trial_not_started(monkeypatch):
    clock, calls = [0.], []
    monkeypatch.setattr(hpo.time, "monotonic", lambda: clock[0])
    def objective(params):
        calls.append(params)
        clock[0] = 2.
        return 0.
    with pytest.raises(TimeoutError, match="cooperative"):
        hpo.optimize(objective, {"x": ("int", 1, 2)}, n_trials=3, timeout_seconds=1)
    assert len(calls) == 1


def test_cancellation_after_objective_prevents_next_trial():
    class Token:
        canceled = False
        def raise_if_requested(self, point):
            assert point == "hpo_objective_boundary"
            if self.canceled:
                raise RuntimeError("test cancellation")
    token, calls = Token(), []
    def objective(params):
        calls.append(params)
        token.canceled = True
        return 0.
    with pytest.raises(RuntimeError, match="test cancellation"):
        hpo.optimize(objective, {"x": ("int", 1, 2)}, n_trials=3, cancellation_token=token)
    assert len(calls) == 1


def test_optional_backend_receives_guarded_objective(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(hpo.time, "monotonic", lambda: clock[0])
    def backend(objective, *args):
        clock[0] = 2.
        objective({"x": 1})
    monkeypatch.setattr(hpo, "_optimize_optuna", backend)
    with pytest.raises(TimeoutError):
        hpo.optimize(lambda _: pytest.fail("expired objective called"), {"x": ("int", 1, 2)},
                     sampler="optuna", timeout_seconds=1)


def test_budget_does_not_change_seeded_results():
    options = dict(search_space={"x": ("int", 1, 8)}, n_trials=3, seed=7)
    assert hpo.optimize(lambda p: p["x"], **options) == hpo.optimize(lambda p: p["x"], timeout_seconds=30, **options)


def seeded(objective, **options):
    return evaluate_seeded_candidates(objective, [{"x": 0}, {"x": 1}], training_seeds=[3, 7],
        directions=["minimize"], aggregation="mean", max_evaluations=4, **options)


def test_seed_budget_is_shared_across_candidates(monkeypatch):
    clock, calls = [0.], []
    monkeypatch.setattr(hpo.time, "monotonic", lambda: clock[0])
    def objective(params, seed):
        calls.append((params["x"], seed))
        clock[0] += 1
        return seed
    with pytest.raises(TimeoutError):
        seeded(objective, timeout_seconds=3)
    assert calls == [(0, 3), (0, 7), (1, 3)]


def test_seed_cancellation_does_not_evaluate_remaining_seeds():
    calls = []
    class Token:
        def raise_if_requested(self, point):
            if calls:
                raise RuntimeError("canceled")
    def objective(params, seed):
        calls.append(seed)
        return 1
    with pytest.raises(RuntimeError, match="canceled"):
        seeded(objective, cancellation_token=Token())
    assert calls == [3]


@pytest.mark.parametrize("options", [{"timeout_seconds": 0}, {"timeout_seconds": True},
                                    {"cancellation_token": object()}])
def test_seed_invalid_budget_never_calls_objective(options):
    with pytest.raises(ValueError):
        seeded(lambda p, s: pytest.fail("invalid budget called"), **options)


def test_seed_budget_preserves_complete_results():
    assert seeded(lambda p, s: p["x"] + s) == seeded(lambda p, s: p["x"] + s, timeout_seconds=30)
