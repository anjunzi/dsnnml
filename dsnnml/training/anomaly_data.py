"""Shared file contract for independent anomaly train/calibration/test windows.

The external dataset owner supplies normal training and calibration windows and
a separately labelled holdout. This loader never re-splits or reorders windows.
Normality, provenance and independence of source observations are semantic
requirements which cannot be established from the four numeric arrays alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AnomalyDataset:
    train_windows: np.ndarray
    calibration_windows: np.ndarray
    test_windows: np.ndarray
    test_labels: np.ndarray
    seq_len: int
    n_sensors: int


class AnomalyDatasetError(ValueError):
    """A file or binding violates the shared anomaly dataset contract."""

    def __init__(
        self, code: str, message: str, field: str = "", category: str = "data_quality"
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.category = category


def _check_model_binding(parameters: dict[str, Any] | None, seq_len: int, n_sensors: int) -> None:
    if parameters is None:
        return
    if not isinstance(parameters, dict):
        raise AnomalyDatasetError(
            "DATASET_VALIDATION_PARAMETER_INVALID", "parameters must be an object",
            "parameters", "training_fit",
        )
    if "seq_len" in parameters:
        value = parameters["seq_len"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise AnomalyDatasetError(
                "DATASET_VALIDATION_PARAMETER_INVALID", "seq_len must be a positive integer",
                "parameters.seq_len", "training_fit",
            )
        if value != seq_len:
            raise AnomalyDatasetError(
                "TRAINING_WINDOW_LENGTH_MISMATCH",
                f"seq_len={value} differs from dataset window length {seq_len}",
                "parameters.seq_len", "training_fit",
            )
    if "sensor_variables" in parameters:
        names = parameters["sensor_variables"]
        if (
            not isinstance(names, list) or not names
            or not all(isinstance(name, str) and name.strip() for name in names)
        ):
            raise AnomalyDatasetError(
                "DATASET_VALIDATION_PARAMETER_INVALID",
                "sensor_variables must be a non-empty list of nonblank strings",
                "parameters.sensor_variables", "training_fit",
            )
        if len({name.strip() for name in names}) != len(names):
            raise AnomalyDatasetError(
                "DATASET_VALIDATION_PARAMETER_INVALID", "sensor_variables must be unique",
                "parameters.sensor_variables", "training_fit",
            )
        if len(names) != n_sensors:
            raise AnomalyDatasetError(
                "TRAINING_SENSOR_COUNT_MISMATCH",
                f"sensor_variables must contain {n_sensors} names in dataset channel order",
                "parameters.sensor_variables", "training_fit",
            )


def load_anomaly_dataset(
    path: Path, parameters: dict[str, Any] | None = None
) -> AnomalyDataset:
    """Read ``window-anomaly-v1`` data for preflight and production execution."""
    names = ("train_windows", "calibration_windows", "test_windows", "test_labels")
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = sorted(set(names) - set(archive.files))
            if missing:
                raise AnomalyDatasetError(
                    "DATASET_MEMBER_MISSING", "NPZ is missing arrays: " + ", ".join(missing)
                )
            arrays = {name: np.asarray(archive[name]) for name in names}
    except AnomalyDatasetError:
        raise
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise AnomalyDatasetError("DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact") from exc

    for name, values in arrays.items():
        if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
            raise AnomalyDatasetError(
                "DATASET_ARRAY_NOT_REAL_NUMERIC", f"{name} must be real numeric data", name
            )
        if not np.isfinite(values).all():
            raise AnomalyDatasetError(
                "DATASET_NON_FINITE_VALUE", f"{name} contains NaN or infinite values", name
            )

    for name in names[:3]:
        values = arrays[name]
        if values.ndim != 3 or values.shape[0] < 2 or values.shape[1] < 2 or values.shape[2] < 1:
            raise AnomalyDatasetError(
                "DATASET_ANOMALY_WINDOW_SHAPE_INVALID",
                f"{name} must have shape (N,T,C), with N>=2, T>=2 and C>=1",
                name,
            )
        if values.shape[1:] != arrays["train_windows"].shape[1:]:
            raise AnomalyDatasetError(
                "DATASET_ANOMALY_WINDOW_ALIGNMENT_INVALID",
                "train, calibration and test windows must share sequence length and sensor count",
                name,
            )

    labels = arrays["test_labels"]
    if labels.ndim != 1 or labels.shape[0] != arrays["test_windows"].shape[0]:
        raise AnomalyDatasetError(
            "DATASET_ROW_ALIGNMENT_INVALID", "test_labels must contain one label per test window",
            "test_labels",
        )
    if not np.array_equal(np.unique(labels), np.array([0, 1])):
        raise AnomalyDatasetError(
            "DATASET_ANOMALY_LABEL_INVALID",
            "test_labels must contain both normal (0) and anomalous (1) windows and no other values",
            "test_labels",
        )

    # Check before casting so float64 overflow and complex/string coercion can
    # never silently turn an invalid file into a runtime float32 dataset.
    limit = np.finfo(np.float32).max
    for name in names[:3]:
        values = arrays[name]
        if np.any(values > limit) or np.any(values < -limit):
            raise AnomalyDatasetError(
                "DATASET_VALUE_OUT_OF_RANGE", f"{name} exceeds the finite float32 range", name
            )
        with np.errstate(over="raise", invalid="raise"):
            arrays[name] = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(arrays[name]).all():
            raise AnomalyDatasetError(
                "DATASET_VALUE_OUT_OF_RANGE", f"{name} becomes non-finite in float32", name
            )
    train = arrays["train_windows"]
    _check_model_binding(parameters, int(train.shape[1]), int(train.shape[2]))
    return AnomalyDataset(
        train, arrays["calibration_windows"], arrays["test_windows"],
        np.ascontiguousarray(labels, dtype=np.int64), int(train.shape[1]), int(train.shape[2]),
    )
