"""Shared file contract for independent anomaly train/calibration/test windows.

The external dataset owner supplies normal training and calibration windows and
a separately labelled holdout. This loader never re-splits or reorders windows.
Normality, provenance and independence of source observations are semantic
requirements which cannot be established from the four numeric arrays alone.
"""

from __future__ import annotations

import shutil
import tempfile
import typing as _typing
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dsnnml._paths import io_path

_NAMES = ("train_windows", "calibration_windows", "test_windows", "test_labels")
_CHUNK_ELEMENTS = 262144


def _chunks(values: np.ndarray, check: _typing.Union[_typing.Callable[[], None], None] = None):
    width = int(np.prod(values.shape[1:], dtype=object))
    rows = max(1, _CHUNK_ELEMENTS // max(1, width))
    for start in range(0, len(values), rows):
        if check is not None:
            check()
        yield start, values[start : start + rows]


@dataclass(frozen=True)
class AnomalyDataset:
    train_windows: np.ndarray
    calibration_windows: np.ndarray
    test_windows: np.ndarray
    test_labels: np.ndarray
    seq_len: int
    n_sensors: int
    validation_windows: _typing.Union[np.ndarray, None] = None

    def training_statistics(
        self, batch_size: int = 1024,
        cancellation_check: _typing.Union[_typing.Callable[[], None], None] = None,
    ) -> _typing.Tuple[np.ndarray, np.ndarray]:
        """Training-only population moments, with at most one float64 batch.

        Two passes avoid the cancellation error of E[x*x] - E[x]**2.
        Calibration and test windows never contribute to these statistics.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        mean = np.zeros(self.n_sensors, dtype=np.float64)
        count = len(self.train_windows) * self.seq_len
        for start in range(0, len(self.train_windows), batch_size):
            if cancellation_check is not None:
                cancellation_check()
            batch = self.train_windows[start : start + batch_size].astype(np.float64)
            mean += batch.sum(axis=(0, 1)) / count
        variance = np.zeros_like(mean)
        for start in range(0, len(self.train_windows), batch_size):
            if cancellation_check is not None:
                cancellation_check()
            batch = self.train_windows[start : start + batch_size].astype(np.float64)
            batch -= mean
            np.square(batch, out=batch)
            variance += batch.sum(axis=(0, 1)) / count
        std = np.sqrt(variance)
        return mean.astype(np.float32), np.where(std < 1e-6, 1.0, std).astype(np.float32)


class AnomalyDatasetError(ValueError):
    """A file or binding violates the shared anomaly dataset contract."""

    def __init__(
        self, code: str, message: str, field: str = "", category: str = "data_quality"
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.category = category


def _check_model_binding(parameters: _typing.Union[_typing.Dict[str, Any], None], seq_len: int, n_sensors: int) -> None:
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
    path: Path, parameters: _typing.Union[_typing.Dict[str, Any], None] = None
) -> AnomalyDataset:
    """Read ``window-anomaly-v1`` into memory; use open_anomaly_dataset for jobs."""
    try:
        with zipfile.ZipFile(path) as source:
            _check_required_members(source)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in _NAMES}
    except AnomalyDatasetError:
        raise
    except (OSError, TypeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise AnomalyDatasetError("DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact") from exc
    return _validated_dataset(arrays, parameters)


def _validated_dataset(
    arrays: _typing.Dict[str, np.ndarray], parameters: _typing.Union[_typing.Dict[str, Any], None],
    *, output_dir: _typing.Union[Path, None] = None, mapped: _typing.Union[_typing.List[np.memmap], None] = None,
    check: _typing.Union[_typing.Callable[[], None], None] = None,
    require_validation: bool = False,
) -> AnomalyDataset:
    """One validation implementation for in-memory and disk-backed readers."""
    for name, values in arrays.items():
        if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
            raise AnomalyDatasetError(
                "DATASET_ARRAY_NOT_REAL_NUMERIC", f"{name} must be real numeric data", name
            )

    names = _NAMES + (("validation_windows",) if require_validation else ())
    for name in _NAMES[:3] + (("validation_windows",) if require_validation else ()):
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
    has_zero = has_one = False
    for _, batch in _chunks(labels, check):
        if not np.isfinite(batch).all():
            raise AnomalyDatasetError(
                "DATASET_NON_FINITE_VALUE", "test_labels contains NaN or infinite values",
                "test_labels",
            )
        has_zero = has_zero or bool(np.any(batch == 0))
        has_one = has_one or bool(np.any(batch == 1))
        if np.any((batch != 0) & (batch != 1)):
            raise AnomalyDatasetError(
                "DATASET_ANOMALY_LABEL_INVALID", "test_labels must contain only 0 and 1",
                "test_labels",
            )
    if not has_zero or not has_one:
        raise AnomalyDatasetError(
            "DATASET_ANOMALY_LABEL_INVALID",
            "test_labels must contain both normal (0) and anomalous (1) windows and no other values",
            "test_labels",
        )

    # Check before casting so float64 overflow and complex/string coercion can
    # never silently turn an invalid file into a runtime float32 dataset.
    limit = np.finfo(np.float32).max
    for name in names:
        values = arrays[name]
        dtype = np.dtype(np.int64 if name == "test_labels" else np.float32)
        if output_dir is None:
            target = np.empty(values.shape, dtype=dtype)
        elif values.dtype == dtype and values.flags.c_contiguous:
            target = values
        else:
            # The source NPY and converted NPY coexist until context exit.
            needed = values.size * dtype.itemsize + 4096
            _require_disk_space(output_dir, needed)
            target = np.lib.format.open_memmap(
                output_dir / (name + ".converted.npy"), mode="w+", dtype=dtype,
                shape=values.shape,
            )
            assert mapped is not None
            mapped.append(target)
        for start, batch in _chunks(values, check):
            if not np.isfinite(batch).all():
                raise AnomalyDatasetError(
                    "DATASET_NON_FINITE_VALUE", f"{name} contains NaN or infinite values", name
                )
            if name != "test_labels" and (np.any(batch > limit) or np.any(batch < -limit)):
                raise AnomalyDatasetError(
                    "DATASET_VALUE_OUT_OF_RANGE", f"{name} exceeds the finite float32 range", name
                )
            if target is not values:
                target[start : start + len(batch)] = batch
        if isinstance(target, np.memmap) and target is not values:
            target.flush()
            target.flags.writeable = False
        arrays[name] = target
    train = arrays["train_windows"]
    _check_model_binding(parameters, int(train.shape[1]), int(train.shape[2]))
    return AnomalyDataset(
        train, arrays["calibration_windows"], arrays["test_windows"],
        arrays["test_labels"], int(train.shape[1]), int(train.shape[2]),
        arrays.get("validation_windows") if require_validation else None,
    )


def _require_disk_space(directory: Path, needed: int) -> None:
    if shutil.disk_usage(directory).free < needed:
        raise AnomalyDatasetError(
            "DATASET_ARTIFACT_UNREADABLE",
            f"insufficient temporary disk space: need at least {needed} additional bytes",
            "artifact",
        )


def _check_required_members(archive: zipfile.ZipFile, names=_NAMES) -> None:
    members = archive.namelist()
    missing = [name for name in names if name + ".npy" not in members]
    if missing:
        raise AnomalyDatasetError(
            "DATASET_MEMBER_MISSING", "NPZ is missing arrays: " + ", ".join(missing)
        )
    if any(members.count(name + ".npy") != 1 for name in names):
        raise AnomalyDatasetError(
            "DATASET_ARTIFACT_UNREADABLE", "NPZ has duplicate required members", "artifact"
        )


@contextmanager
def open_anomaly_dataset(
    path: Path, parameters: _typing.Union[_typing.Dict[str, Any], None] = None, *, workspace: _typing.Union[Path, None] = None,
    cancellation_check: _typing.Union[_typing.Callable[[], None], None] = None,
    _require_validation: bool = False,
) -> _typing.Iterator[AnomalyDataset]:
    """Expand NPZ members in bounded chunks, then expose validated memory maps.

    The external contract is unchanged. The default reads four exact NPY members;
    the internal search wrapper additionally requires validation_windows.
    Archive paths are never used as output paths. Other extra members are
    ignored. Arrays are valid only inside the context. Normal completion,
    exceptions and cooperative cancellation close Windows maps before removing
    this invocation's temporary directory. A killed process can leave scratch
    files, which follow the service's job-directory retention policy.

    Memory is bounded by a validation chunk (or one unusually large window),
    not the uncompressed NPZ size. Disk must hold required uncompressed NPYs and
    any float32/int64 conversion copies. OS page cache is not an RSS guarantee.
    """
    names = _NAMES + (("validation_windows",) if _require_validation else ())
    if workspace is not None:
        # Scratch paths stay local to this context; never persist the Windows
        # extended spelling as dataset or artifact identity.
        workspace = io_path(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
    mapped: _typing.List[np.memmap] = []
    with tempfile.TemporaryDirectory(
        prefix="anomaly-data-", dir=str(workspace) if workspace is not None else None,
    ) as temporary:
        directory = Path(temporary)
        try:
            try:
                arrays = {}
                with zipfile.ZipFile(path) as archive:
                    _check_required_members(archive, names)
                    _require_disk_space(
                        directory, sum(archive.getinfo(name + ".npy").file_size for name in names)
                    )
                    for name in names:
                        target = directory / (name + ".npy")
                        with archive.open(name + ".npy") as source, target.open("wb") as output:
                            while True:
                                if cancellation_check is not None:
                                    cancellation_check()
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                output.write(chunk)
                        values = np.load(target, mmap_mode="r", allow_pickle=False)
                        if not isinstance(values, np.memmap):
                            # A malicious .npy member may actually be a nested
                            # ZIP. np.load then owns an NpzFile handle, which
                            # must be closed before Windows scratch cleanup.
                            if isinstance(values, np.lib.npyio.NpzFile):
                                values.close()
                            raise ValueError("NPZ members must be NPY arrays")
                        mapped.append(values)
                        arrays[name] = values
                result = _validated_dataset(
                    arrays, parameters, output_dir=directory, mapped=mapped,
                    check=cancellation_check, require_validation=_require_validation,
                )
            except AnomalyDatasetError:
                raise
            except (OSError, TypeError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                raise AnomalyDatasetError(
                    "DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact"
                ) from exc
            yield result
        finally:
            for values in reversed(mapped):
                # NumPy has no public memmap.close(); Windows requires closing
                # the underlying mapping before the scratch files can be removed.
                values._mmap.close()


def open_anomaly_search_dataset(path, parameters=None, *, workspace=None, cancellation_check=None):
    """Internal five-array search contract; validation is supplied, never split.

    The added normal validation windows are independent of training, threshold
    calibration and labelled test windows. Numeric checks cannot prove that
    semantic independence; it remains a dataset-owner obligation.
    """
    return open_anomaly_dataset(path, parameters, workspace=workspace,
        cancellation_check=cancellation_check, _require_validation=True)
