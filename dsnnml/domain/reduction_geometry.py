"""Shared standalone POD/DMD chronological training partition arithmetic."""

import math


def snapshot_training_rows(samples, component):
    rows = min(samples - 1, max(2, int(math.floor(samples * .8))))
    return max(3, rows) if component == "DMDReducer" else rows
