"""Batchwise physical regression metrics with O(outputs) retained state.

Matches CNN's float64 definitions: macro R2/RMSE/MAE/MAPE, global maximum
error, and one flattened relative L2. MAPE is a ratio, not a percentage.
No predictions, targets or batch history are retained after update().
"""

from __future__ import annotations

import math

import numpy as np

from dsnnml.training.metrics import MetricResult


class RegressionAccumulator:
    """Merge finite (samples, outputs) batches without changing caller arrays.

    Target variance uses centered batch moments and Chan's merge, avoiding
    cancellation in sum(y*y)-sum(y)**2/n. Results may differ by floating-point
    roundoff from a full-array reduction. Invalid updates leave state intact.
    finalize() is repeatable and does not prevent subsequent updates.
    """

    def __init__(self, variable_names: list[str]) -> None:
        if (
            not isinstance(variable_names, list) or not variable_names
            or any(not isinstance(name, str) or not name.strip() for name in variable_names)
            or len(set(variable_names)) != len(variable_names)
        ):
            raise ValueError("variable_names must contain distinct nonblank strings")
        self._names = tuple(variable_names)
        self._count = 0
        self._state = {
            name: np.zeros(len(self._names), dtype=np.float64)
            for name in ("mean", "m2", "sse", "absolute", "percentage", "maximum", "target_square")
        }

    @property
    def sample_count(self) -> int:
        return self._count

    def update(self, prediction: np.ndarray, target: np.ndarray) -> None:
        for values in (prediction, target):
            if (
                not isinstance(values, np.ndarray) or values.dtype.kind not in "iuf"
                or values.ndim != 2 or values.shape[0] < 1
                or values.shape[1] != len(self._names) or not np.isfinite(values).all()
            ):
                raise ValueError("metric batches must be finite real nonempty (N,K) arrays")
        if prediction.shape != target.shape:
            raise ValueError("prediction and target batch shapes must match")
        rows = len(target)
        count = self._count + rows
        old = self._state
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                predicted = prediction.astype(np.float64)
                actual = target.astype(np.float64)
                error = predicted - actual
                absolute = np.abs(error)
                mean = actual.mean(axis=0)
                delta = mean - old["mean"]
                centered = actual - mean
                state = {
                    "mean": old["mean"] + delta * (rows / count),
                    "m2": old["m2"] + (centered * centered).sum(axis=0)
                          + delta * delta * (self._count * rows / count),
                    "sse": old["sse"] + (error * error).sum(axis=0),
                    "absolute": old["absolute"] + absolute.sum(axis=0),
                    "percentage": old["percentage"] + (absolute / (np.abs(actual) + 1e-8)).sum(axis=0),
                    "maximum": np.maximum(old["maximum"], absolute.max(axis=0)),
                    "target_square": old["target_square"] + (actual * actual).sum(axis=0),
                }
                if not all(np.isfinite(value).all() for value in state.values()):
                    raise ValueError("regression metric accumulation is not finite")
        except FloatingPointError as exc:
            raise ValueError("regression metric accumulation exceeds finite float64 range") from exc
        self._state, self._count = state, count

    def finalize(self) -> tuple[MetricResult, float]:
        """Return independent per-output/macro metrics and global relative L2."""
        if self._count == 0:
            raise ValueError("cannot finalize regression metrics without samples")
        values = self._state
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                by_metric = {
                    "r2": 1.0 - values["sse"] / (values["m2"] + 1e-8),
                    "rmse": np.sqrt(values["sse"] / self._count),
                    "mae": values["absolute"] / self._count,
                    "mape": values["percentage"] / self._count,
                    "max_error": values["maximum"],
                }
                summary = {
                    name: float(column.max() if name == "max_error" else column.mean())
                    for name, column in by_metric.items()
                }
                relative_l2 = math.sqrt(float(values["sse"].sum())) / max(
                    math.sqrt(float(values["target_square"].sum())), 1e-12,
                )
                if not all(math.isfinite(value) for value in (*summary.values(), relative_l2)):
                    raise ValueError("regression metrics are not finite")
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("regression metrics exceed finite float64 range") from exc
        per_variable = {
            name: {metric: float(column[index]) for metric, column in by_metric.items()}
            for index, name in enumerate(self._names)
        }
        return MetricResult(**summary, per_variable=per_variable), relative_l2
