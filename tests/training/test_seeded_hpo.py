"""Pure callbacks only: no model, training, GPU or external dependencies."""

import math

import pytest

from dsnnml.training.seeded_hpo import evaluate_seeded_candidates


def run(objective, **overrides):
    options = dict(candidates=[{"x": 0}, {"x": 1}], training_seeds=[3, 7],
                   directions=["minimize"], aggregation="mean", max_evaluations=4)
    options.update(overrides)
    return evaluate_seeded_candidates(objective, **options)


def test_same_seeds_raw_evidence_mean_and_population_std():
    calls = []
    def objective(params, seed):
        calls.append((params["x"], seed))
        return params["x"] + seed
    result = run(objective)
    assert calls == [(0, 3), (0, 7), (1, 3), (1, 7)]
    trial = result.trials[0]
    assert trial.training_seeds == (3, 7)
    assert trial.seed_values == ((3.0,), (7.0,))
    assert trial.mean_values == (5.0,)
    assert trial.population_std == pytest.approx((2.0,))
    assert trial.worst_values == (7.0,)
    assert result.best_params == {"x": 0}


def test_mean_and_worst_can_select_different_candidates():
    def objective(params, seed):
        return (0 if seed == 3 else 10) if params["x"] == 0 else 6
    assert run(objective).best_params == {"x": 0}
    assert run(objective, aggregation="worst").best_params == {"x": 1}


def test_mixed_directions_keep_pareto_without_implicit_winner():
    result = run(lambda p, s: (p["x"] + s, p["x"] + s),
                 directions=["minimize", "maximize"], aggregation="worst")
    assert [t.values for t in result.trials] == [(7.0, 3.0), (8.0, 4.0)]
    assert len(result.pareto_front) == 2
    assert result.best_params is None and result.best_value is None


def test_callback_mutation_cannot_change_next_seed_or_record():
    candidates = [{"nested": [1]}]
    def objective(params, seed):
        params["nested"].append(seed)
        return len(params["nested"])
    result = run(objective, candidates=candidates)
    assert candidates == [{"nested": [1]}]
    assert result.trials[0].params == candidates[0]
    assert result.trials[0].seed_values == ((2.0,), (2.0,))


@pytest.mark.parametrize("override", [
    {"training_seeds": []}, {"training_seeds": [1, 1]},
    {"training_seeds": [True]}, {"training_seeds": [-1]},
    {"training_seeds": [2**32]}, {"training_seeds": list(range(17))},
    {"candidates": []}, {"candidates": [1]}, {"candidates": [{}] * 17},
    {"max_evaluations": 3}, {"max_evaluations": True},
    {"max_evaluations": 257}, {"directions": []},
    {"directions": ["min"]}, {"aggregation": "best"},
])
def test_invalid_plan_never_invokes_callback(override):
    with pytest.raises(ValueError):
        run(lambda p, s: pytest.fail("called invalid plan"), **override)


def test_bad_seed_result_aborts_without_ranking_partial_evidence():
    calls = []
    def objective(params, seed):
        calls.append(seed)
        return 1 if seed == 3 else float("nan")
    with pytest.raises(ValueError, match="finite"):
        run(objective)
    assert calls == [3, 7]


def test_large_finite_values_do_not_overflow_statistics():
    result = run(lambda p, s: -1e308 if s == 3 else 1e308)
    assert result.trials[0].mean_values == (0.0,)
    assert math.isfinite(result.trials[0].population_std[0])
    assert result.trials[0].population_std == (1e308,)


def test_single_seed_has_zero_deviation_and_stable_tie():
    result = run(lambda p, s: 2, training_seeds=[3])
    assert result.trials[0].population_std == (0.0,)
    assert result.best_params == {"x": 0}


def test_callback_failure_does_not_skip_seed_or_continue_candidates():
    calls = []
    def objective(params, seed):
        calls.append((params["x"], seed))
        if seed == 7:
            raise RuntimeError("training failed")
        return 1
    with pytest.raises(RuntimeError, match="training failed"):
        run(objective)
    assert calls == [(0, 3), (0, 7)]


def test_external_plan_mutation_during_callback_does_not_change_execution():
    candidates, seeds, directions = [{"x": 0}, {"x": 1}], [3, 7], ["minimize"]
    def objective(params, seed):
        candidates[1]["x"] = 100
        seeds[:] = [9]
        directions[:] = ["maximize"]
        return params["x"] + seed
    result = run(objective, candidates=candidates, training_seeds=seeds,
                 directions=directions)
    assert result.trials[1].seed_values == ((4.0,), (8.0,))
    assert result.directions == ["minimize"]
    assert result.best_params == {"x": 0}
