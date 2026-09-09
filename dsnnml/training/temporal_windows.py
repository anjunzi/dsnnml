"""Leakage-free row plans for a future same-grid, one-step field forecaster.

This module does not register a production graph, fit a POD basis, load data,
or materialize windows. Times are strictly increasing seconds in one trajectory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TemporalWindowPlan:
    """A bounded-memory view of history slices and their next-row targets."""

    start: int
    stop: int
    sequence_length: int
    stride: int = 1

    def __post_init__(self):
        for name in ("start", "stop", "sequence_length", "stride"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.start < 0 or self.sequence_length < 1 or self.stride < 1:
            raise ValueError("start must be nonnegative; sequence_length and stride must be positive")
        if self.stop - self.start <= self.sequence_length:
            raise ValueError("each split needs a history window and at least one next-row target")

    def __len__(self):
        return (self.stop - self.start - self.sequence_length - 1) // self.stride + 1

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("temporal window index out of range")
        start = self.start + index * self.stride
        target = start + self.sequence_length
        return slice(start, target), target


def plan_temporal_splits(times, *, sequence_length, train_fraction=0.70,
                         validation_fraction=0.15, stride=1):
    """Split the trajectory first; history and target never cross a split.

    The first version accepts regular sampling only. One step is the next
    observation, not a continuously variable forecast horizon. Validation and
    test histories contain their own observed rows (teacher-forced evaluation),
    not recursively generated predictions. Fractions select row counts by floor.
    """
    values = np.asarray(times)
    if values.ndim != 1 or len(values) < 3 or values.dtype.kind not in "ifu":
        raise ValueError("times must be a one-dimensional numeric trajectory")
    values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("times must be finite")
    steps = np.diff(values)
    if not np.isfinite(steps).all() or not np.all(steps > 0):
        raise ValueError("times must be strictly increasing")
    if not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
        raise ValueError("the initial temporal contract requires regular sampling")
    for name, fraction in (("train_fraction", train_fraction), ("validation_fraction", validation_fraction)):
        if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
                or not math.isfinite(fraction) or not 0 < fraction < 1):
            raise ValueError(f"{name} must be finite and strictly between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("a nonempty holdout fraction is required")
    train_stop = math.floor(len(values) * train_fraction)
    validation_stop = train_stop + math.floor(len(values) * validation_fraction)
    return {
        name: TemporalWindowPlan(start, stop, sequence_length, stride)
        for name, start, stop in (
            ("train", 0, train_stop),
            ("validation", train_stop, validation_stop),
            ("test", validation_stop, len(values)),
        )
    }
