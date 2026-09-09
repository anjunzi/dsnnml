import numpy as np
import pytest

from dsnnml.training.temporal_windows import TemporalWindowPlan, plan_temporal_splits


def test_split_before_windows_and_targets_stay_in_their_partition():
    plans = plan_temporal_splits(np.arange(40) * 0.1, sequence_length=3)
    assert {name: len(plan) for name, plan in plans.items()} == {"train": 25, "validation": 3, "test": 3}
    observed_rows = []
    for plan in plans.values():
        rows = set()
        for history, target in plan:
            assert history.stop == target
            assert history.stop - history.start == 3
            assert plan.start <= history.start < target < plan.stop
            rows.update(range(history.start, target + 1))
        observed_rows.append(rows)
    assert not observed_rows[0] & observed_rows[1]
    assert not observed_rows[1] & observed_rows[2]
    assert not observed_rows[0] & observed_rows[2]


def test_stride_and_last_target():
    plan = TemporalWindowPlan(10, 20, 3, 2)
    assert [target for _, target in plan] == [13, 15, 17, 19]
    with pytest.raises(IndexError):
        plan[len(plan)]
    with pytest.raises(IndexError):
        plan[-1]


def test_minimum_partition_has_exactly_one_window():
    plans = plan_temporal_splits(np.arange(20), sequence_length=2)
    assert len(plans["validation"]) == len(plans["test"]) == 1
    assert plans["validation"][0] == (slice(14, 16), 16)


@pytest.mark.parametrize("times", [[], [0, 1], [0, 1, 1], [0, 2, 1],
    [0, 1, float("nan")], [0, 1, float("inf")], [0, 1, 3],
    [[0, 1, 2]], [False, True, True], ["0", "1", "2"]])
def test_invalid_time_axis(times):
    with pytest.raises(ValueError):
        plan_temporal_splits(times, sequence_length=1)


@pytest.mark.parametrize("kwargs", [
    {"sequence_length": 0}, {"sequence_length": True}, {"sequence_length": 6},
    {"sequence_length": 2, "stride": 0}, {"sequence_length": 2, "stride": True},
    {"sequence_length": 2, "train_fraction": float("nan")},
    {"sequence_length": 2, "validation_fraction": True},
    {"sequence_length": 2, "train_fraction": 0.9, "validation_fraction": 0.1},
])
def test_invalid_parameters_and_insufficient_holdout(kwargs):
    with pytest.raises(ValueError):
        plan_temporal_splits(np.arange(40), **kwargs)


def test_plan_does_not_materialize_large_window_index_arrays():
    plan = TemporalWindowPlan(0, 10**9, 1000, 2)
    assert len(plan) == 499999500
    assert plan[0] == (slice(0, 1000), 1000)
    assert len(vars(plan)) == 4
