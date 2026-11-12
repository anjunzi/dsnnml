"""Explicit finite-candidate, repeated-seed evaluation; no HTTP/training policy.

The callback receives (owned_params, training_seed), and MUST construct fresh
training state for each call. This module never seeds or resets global RNGs.
Exceptions abort the search: partial evidence never becomes a winning result.
"""

import copy
import math
from dataclasses import dataclass

from dsnnml.training.hpo import HPOResult, Trial, _budget_check, _objective_values, _pareto_front


@dataclass
class SeededTrial(Trial):
    training_seeds: tuple
    seed_values: tuple
    mean_values: tuple
    population_std: tuple
    worst_values: tuple
    aggregation: str


def _statistics(rows, directions):
    means, deviations, worst = [], [], []
    for column, direction in zip(zip(*rows), directions):
        scale = max(abs(v) for v in column)
        scaled = [v / scale for v in column] if scale else [0.0] * len(column)
        mean = math.fsum(scaled) / len(column)
        variance = math.fsum((v - mean) ** 2 for v in scaled) / len(column)
        means.append(mean * scale)
        deviations.append(math.sqrt(variance) * scale)
        worst.append(max(column) if direction == "minimize" else min(column))
    return tuple(means), tuple(deviations), tuple(worst)


def evaluate_seeded_candidates(objective, candidates, *, training_seeds,
                               directions, aggregation, max_evaluations,
                               timeout_seconds=None, cancellation_token=None):
    """Evaluate every candidate on the SAME ordered, unique seed list.

    1..16 candidates × 1..16 seeds, explicit call budget 1..256. ``mean``
    ranks arithmetic means, ``worst`` ranks direction-aware worst observations.
    Population deviations describe these samples, not confidence intervals.
    Multi-objective results retain all nondominated trials; no implicit winner
    or model is selected. Single-objective ties retain original candidate order.
    max_evaluations limits callbacks, not epochs or resources. Optional time and
    cancellation checks are cooperative, before/after each seed and on return;
    one budget spans all candidates, seeds, aggregation and selection.
    """
    check = _budget_check(timeout_seconds, cancellation_token)
    if not callable(objective):
        raise ValueError("objective must be callable")
    if not isinstance(candidates, (list, tuple)) or not 1 <= len(candidates) <= 16:
        raise ValueError("candidates must contain 1..16 parameter dictionaries")
    if any(not isinstance(p, dict) for p in candidates):
        raise ValueError("each candidate must be a parameter dictionary")
    if not isinstance(training_seeds, (list, tuple)) or not 1 <= len(training_seeds) <= 16:
        raise ValueError("training_seeds must contain 1..16 unique integers")
    if any(type(s) is not int or not 0 <= s < 2**32 for s in training_seeds):
        raise ValueError("training seeds must be integers in [0,2**32)")
    seeds = tuple(training_seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate training seeds")
    if not isinstance(directions, (list, tuple)) or not directions or any(
        d not in ("minimize", "maximize") for d in directions
    ):
        raise ValueError("directions must contain minimize or maximize")
    directions = list(directions)
    if aggregation not in ("mean", "worst"):
        raise ValueError("aggregation must be mean or worst")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 256:
        raise ValueError("max_evaluations must be an integer in [1,256]")
    if len(candidates) * len(seeds) > max_evaluations:
        raise ValueError("candidate/seed product exceeds max_evaluations")
    owned = copy.deepcopy(candidates)
    check()
    trials = []
    for params in owned:
        rows = []
        for seed in seeds:
            check()
            output = objective(copy.deepcopy(params), seed)
            check()
            rows.append(_objective_values(output, directions))
        rows = tuple(rows)
        means, deviations, worst = _statistics(rows, directions)
        values = means if aggregation == "mean" else worst
        _objective_values(values, directions)
        _objective_values(deviations, directions)
        trials.append(SeededTrial(copy.deepcopy(params), values, seeds, rows,
                                  means, deviations, worst, aggregation))
    result = HPOResult(trials=trials, directions=directions)
    if len(directions) > 1:
        result.pareto_front = _pareto_front(trials, directions)
    else:
        best = min(trials, key=lambda t: t.values[0] if directions[0] == "minimize"
                   else -t.values[0])
        result.best_params = copy.deepcopy(best.params)
        result.best_value = best.values[0]
    check()
    return result
