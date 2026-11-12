"""Pure finite enumeration of history feasibility; no models or training."""

from itertools import accumulate, product

import pytest

from dsnnml.service.sac_parent_numerical import _selected_episode


@pytest.mark.parametrize("episodes,horizon", product(range(1, 5), repeat=2))
def test_budget_feasibility_matches_enumerated_episode_lengths(episodes, horizon):
    for batch in range(1, episodes * horizon + 1):
        possible = set()
        for lengths in product(range(1, horizon + 1), repeat=episodes):
            cumulative = list(accumulate(lengths))
            eligible = [i + 1 for i, steps in enumerate(cumulative) if steps >= batch]
            if eligible:
                possible.add((eligible[0], sum(lengths) - batch + 1))
        for first, updates in product(range(1, episodes + 1), range(0, episodes * horizon + 2)):
            history = [dict(episode=i, mean_return=-1.) for i in range(first, episodes + 1)]
            report = dict(history=history, updates=updates, best_episode=first)
            params = dict(episodes=episodes, horizon=horizon, batch_size=batch)
            if (first, updates) in possible:
                assert _selected_episode(report, params) == first
            else:
                with pytest.raises(ValueError):
                    _selected_episode(report, params)


@pytest.mark.parametrize("fault", ["empty", "not_list", "gap", "bool_episode", "non_dict",
                                  "nan", "bool_return", "bool_updates", "wrong_best", "bool_best"])
def test_malformed_history_rejected(fault):
    report = dict(history=[dict(episode=1, mean_return=-1.), dict(episode=2, mean_return=-1.)],
                  updates=7, best_episode=1)
    if fault == "empty":
        report["history"] = []
    elif fault == "not_list":
        report["history"] = {}
    elif fault == "gap":
        report["history"][1]["episode"] = 3
    elif fault == "bool_episode":
        report["history"][0]["episode"] = True
    elif fault == "non_dict":
        report["history"][0] = None
    elif fault == "nan":
        report["history"][0]["mean_return"] = float("nan")
    elif fault == "bool_return":
        report["history"][0]["mean_return"] = False
    elif fault == "bool_updates":
        report["updates"] = True
    else:
        report["best_episode"] = True if fault == "bool_best" else 2
    with pytest.raises(ValueError):
        _selected_episode(report, dict(episodes=2, horizon=4, batch_size=2))
