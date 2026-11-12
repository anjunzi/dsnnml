from __future__ import annotations

import gc
import tracemalloc
import weakref

import numpy as np
import pytest
import torch

from dsnnml.training.streaming_regression import RegressionAccumulator


def _reference(prediction, target):
    # Independent float64 reference; exact-zero targets use the declared fallback.
    predicted = torch.from_numpy(prediction).double()
    actual = torch.from_numpy(target).double()
    error = predicted - actual
    absolute = error.abs()
    metrics = {
        "r2": torch.tensor([
            (1 - float(e.square().sum()) / float((t - t.mean()).square().sum()))
            if bool((t != t[0]).any()) else float(bool((e == 0).all()))
            for e, t in zip(error.T, actual.T)
        ], dtype=torch.float64),
        "rmse": error.square().mean(0).sqrt(),
        "mae": absolute.mean(0),
        "mape": (absolute / torch.where(actual == 0, 1e-8, actual.abs())).mean(0),
        "max_error": absolute.max(0).values,
    }
    relative = float(torch.linalg.norm(error) / torch.linalg.norm(actual).clamp_min(1e-12))
    return metrics, relative


@pytest.mark.parametrize("batch_size", [1, 7, 64, 1000])
@pytest.mark.parametrize("scenario", ["random", "zero", "constant", "large", "offset", "perfect"])
def test_batch_partition_matches_existing_physical_metric_definitions(batch_size, scenario):
    rng = np.random.default_rng(34)
    target = rng.normal(size=(103, 3)).astype(np.float32)
    if scenario == "zero":
        target.fill(0)
    elif scenario == "constant":
        target[:] = [30, -5, 0]
    elif scenario == "large":
        target *= np.float32(1e30)
    elif scenario == "offset":
        target = (target * 0.01 + 10000).astype(np.float32)
    noise = rng.normal(size=target.shape).astype(np.float32)
    if scenario == "large":
        noise *= np.float32(1e29)
    predicted = target.copy() if scenario == "perfect" else target + noise
    expected, relative = _reference(predicted, target)
    accumulator = RegressionAccumulator(["a", "b", "c"])
    for start in range(0, len(target), batch_size):
        accumulator.update(predicted[start:start + batch_size], target[start:start + batch_size])
    result, actual_relative = accumulator.finalize()
    assert accumulator.sample_count == len(target)
    for metric, columns in expected.items():
        for index, name in enumerate(["a", "b", "c"]):
            assert result.per_variable[name][metric] == pytest.approx(float(columns[index]), rel=1e-8, abs=1e-9)
        summary = float(columns.max() if metric == "max_error" else columns.mean())
        assert getattr(result, metric) == pytest.approx(summary, rel=1e-8, abs=1e-9)
    assert actual_relative == pytest.approx(relative, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("prediction,target", [
    (np.ones((0, 2)), np.ones((0, 2))),
    (np.ones((3, 2)), np.ones((2, 2))),
    (np.ones((3, 1)), np.ones((3, 1))),
    (np.ones(2), np.ones(2)),
    (np.ones((2, 2), dtype=bool), np.ones((2, 2))),
    (np.ones((2, 2), dtype=complex), np.ones((2, 2))),
    (np.full((2, 2), np.nan), np.ones((2, 2))),
    (np.ones((2, 2)), np.full((2, 2), np.inf)),
    (np.full((2, 2), 1e300), np.ones((2, 2))),
    ([[1, 2]], np.ones((1, 2))),
])
def test_invalid_update_preserves_previously_accumulated_state(prediction, target):
    accumulator = RegressionAccumulator(["a", "b"])
    accumulator.update(np.ones((2, 2)), np.zeros((2, 2)))
    expected = accumulator.finalize()
    with pytest.raises(ValueError):
        accumulator.update(prediction, target)
    assert accumulator.sample_count == 2
    assert accumulator.finalize() == expected


@pytest.mark.parametrize("names", [[], ["a", "a"], [""], [" "], [1], "a", None])
def test_invalid_names_are_rejected(names):
    with pytest.raises(ValueError):
        RegressionAccumulator(names)


def test_empty_accumulator_cannot_produce_a_successful_report():
    with pytest.raises(ValueError, match="without samples"):
        RegressionAccumulator(["a"]).finalize()


def test_inputs_are_not_mutated_or_retained_and_results_are_independent():
    prediction = np.array([[2, 4], [3, 5]], dtype=np.float32)
    target = np.ones((2, 2), dtype=np.float32)
    prediction.flags.writeable = target.flags.writeable = False
    refs = [weakref.ref(prediction), weakref.ref(target)]
    names = ["a", "b"]
    accumulator = RegressionAccumulator(names)
    accumulator.update(prediction, target)
    names[0] = "caller changed list"
    first, relative = accumulator.finalize()
    first.per_variable["a"]["rmse"] = -1
    assert accumulator.finalize()[0].per_variable["a"]["rmse"] > 0
    del prediction, target
    gc.collect()
    assert all(reference() is None for reference in refs)
    accumulator.update(np.ones((1, 2)), np.ones((1, 2)))
    assert accumulator.sample_count == 3
    assert accumulator.finalize()[1] < relative


def test_retained_memory_does_not_grow_with_processed_samples():
    prediction = np.arange(512, dtype=np.float32).reshape(128, 4)
    target = prediction + 1
    accumulator = RegressionAccumulator(["a", "b", "c", "d"])
    for _ in range(10):
        accumulator.update(prediction, target)
    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        for _ in range(1000):
            accumulator.update(prediction, target)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert accumulator.sample_count == 129280
    assert current - baseline < 65536
    assert peak - baseline < 262144
