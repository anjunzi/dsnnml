"""Shared in-memory ``grid-supervised-v1`` CNN regression data contract.

Splits and grid axes are supplied by the data owner. This loader does not split,
pad, interpolate or reorder grid axes, and does not establish source independence.
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_SPLITS = ("train", "validation", "test")
_NAMES = tuple(split + suffix for split in _SPLITS for suffix in ("_grids", "_targets"))


@dataclass(frozen=True)
class CnnDataset:
    train_grids: np.ndarray
    train_targets: np.ndarray
    validation_grids: np.ndarray
    validation_targets: np.ndarray
    test_grids: np.ndarray
    test_targets: np.ndarray

    @property
    def in_channels(self) -> int:
        return int(self.train_grids.shape[1])

    @property
    def n_outputs(self) -> int:
        return int(self.train_targets.shape[1])

    @property
    def grid_height(self) -> int:
        return int(self.train_grids.shape[2])

    @property
    def grid_width(self) -> int:
        return int(self.train_grids.shape[3])


class CnnDatasetError(ValueError):
    """A file or model binding violates the shared grid data contract."""

    def __init__(
        self, code: str, message: str, field: str = "", category: str = "data_quality"
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.category = category


def _read_arrays(path: Path) -> dict[str, np.ndarray]:
    """Check exact archive members and declared allocation sizes before loading."""
    required = {name + ".npy" for name in _NAMES}
    try:
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            if len(members) != len(set(members)):
                raise CnnDatasetError(
                    "DATASET_ARTIFACT_UNREADABLE", "NPZ member names must be unique", "artifact"
                )
            unexpected = sorted(set(members) - required)
            if unexpected:
                raise CnnDatasetError(
                    "DATASET_MEMBER_UNEXPECTED",
                    "NPZ must contain only the six declared grid/target members: "
                    + ", ".join(unexpected), "artifact",
                )
            missing = sorted(required - set(members))
            if missing:
                raise CnnDatasetError(
                    "DATASET_MEMBER_MISSING", "NPZ is missing members: " + ", ".join(missing),
                    "artifact",
                )
            if sum(item.file_size for item in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
                raise CnnDatasetError(
                    "DATASET_ARTIFACT_TOO_LARGE",
                    f"uncompressed NPZ members exceed {MAX_UNCOMPRESSED_BYTES} bytes", "artifact",
                )
            for name in _NAMES:
                member = archive.getinfo(name + ".npy")
                with archive.open(member) as source:
                    version = np.lib.format.read_magic(source)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(source)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(source)
                    else:
                        raise CnnDatasetError(
                            "DATASET_ARTIFACT_UNREADABLE",
                            "grid-supervised-v1 supports NPY member versions 1.0 and 2.0 only",
                            name,
                        )
                    # NumPy classifies timedelta as a number, but it is not a physical scalar.
                    if dtype.kind not in "iuf":
                        raise CnnDatasetError(
                            "DATASET_ARRAY_NOT_REAL_NUMERIC", f"{name} must be real numeric data",
                            name,
                        )
                    if any(isinstance(size, bool) or not isinstance(size, int) or size < 0
                           for size in shape):
                        raise CnnDatasetError(
                            "DATASET_ARTIFACT_UNREADABLE", "invalid NPY shape declaration", name
                        )
                    expected_bytes = source.tell() + math.prod(shape) * dtype.itemsize
                    if expected_bytes > MAX_UNCOMPRESSED_BYTES:
                        raise CnnDatasetError(
                            "DATASET_ARTIFACT_TOO_LARGE", "NPY declared allocation exceeds limit",
                            name,
                        )
                    if expected_bytes != member.file_size:
                        raise CnnDatasetError(
                            "DATASET_ARTIFACT_UNREADABLE",
                            "NPY declared shape/dtype does not match member byte length", name,
                        )
            arrays = {}
            for name in _NAMES:
                with archive.open(name + ".npy") as source:
                    arrays[name] = np.lib.format.read_array(source, allow_pickle=False)
            return arrays
    except CnnDatasetError:
        raise
    except (OSError, TypeError, ValueError, KeyError, EOFError, RuntimeError,
            MemoryError, zipfile.BadZipFile) as exc:
        raise CnnDatasetError("DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact") from exc


def _check_binding(parameters: dict[str, Any] | None, data: CnnDataset) -> None:
    if parameters is None:
        return
    if not isinstance(parameters, dict):
        raise CnnDatasetError(
            "DATASET_VALIDATION_PARAMETER_INVALID", "parameters must be an object",
            "parameters", "training_fit",
        )
    for name, size, mismatch_code in (
        ("input_variables", data.in_channels, "TRAINING_INPUT_COUNT_MISMATCH"),
        ("output_variables", data.n_outputs, "TRAINING_OUTPUT_COUNT_MISMATCH"),
    ):
        if name not in parameters:
            continue
        values = parameters[name]
        if (
            not isinstance(values, list) or not values
            or not all(isinstance(value, str) and value.strip() for value in values)
            or len({value.strip() for value in values}) != len(values)
        ):
            raise CnnDatasetError(
                "DATASET_VALIDATION_PARAMETER_INVALID",
                f"{name} must contain distinct nonblank strings",
                "parameters." + name, "training_fit",
            )
        if len(values) != size:
            raise CnnDatasetError(
                mismatch_code, f"{name} must contain {size} names in dataset axis order",
                "parameters." + name, "training_fit",
            )
    for name, size in (("grid_height", data.grid_height), ("grid_width", data.grid_width)):
        if name not in parameters:
            continue
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise CnnDatasetError(
                "DATASET_VALIDATION_PARAMETER_INVALID", f"{name} must be an integer >=2",
                "parameters." + name, "training_fit",
            )
        if value != size:
            raise CnnDatasetError(
                "TRAINING_" + name.upper() + "_MISMATCH",
                f"{name}={value} differs from dataset axis size {size}",
                "parameters." + name, "training_fit",
            )


def load_cnn_dataset(path: Path, parameters: dict[str, Any] | None = None) -> CnnDataset:
    """Read exactly six NPY v1/v2 arrays; all uncompressed members total <=256 MiB.

    This is an in-memory loader, not a streaming reader. The archive limit is
    not a bound on total training RSS, conversion copies or GPU allocations.
    """
    arrays = _read_arrays(path)
    limit = np.finfo(np.float32).max
    for name, values in arrays.items():
        if values.dtype.kind not in "iuf":
            raise CnnDatasetError(
                "DATASET_ARRAY_NOT_REAL_NUMERIC", f"{name} must be real numeric data", name
            )
        if not np.isfinite(values).all():
            raise CnnDatasetError(
                "DATASET_NON_FINITE_VALUE", f"{name} contains NaN or infinite values", name
            )
        if values.size and (values.min() < -limit or values.max() > limit):
            raise CnnDatasetError(
                "DATASET_VALUE_OUT_OF_RANGE", f"{name} exceeds the finite float32 range", name
            )
    for split in _SPLITS:
        grids, targets = arrays[split + "_grids"], arrays[split + "_targets"]
        if (
            grids.ndim != 4 or grids.shape[0] < 2 or grids.shape[1] < 1
            or grids.shape[2] < 2 or grids.shape[3] < 2
        ):
            raise CnnDatasetError(
                "DATASET_GRID_SHAPE_INVALID",
                f"{split}_grids must have shape (N,C,H,W), N>=2, C>=1, H/W>=2",
                split + "_grids",
            )
        if targets.ndim != 2 or targets.shape[0] < 2 or targets.shape[1] < 1:
            raise CnnDatasetError(
                "DATASET_TARGET_SHAPE_INVALID",
                f"{split}_targets must have shape (N,K), N>=2 and K>=1", split + "_targets",
            )
        if grids.shape[0] != targets.shape[0]:
            raise CnnDatasetError(
                "DATASET_ROW_ALIGNMENT_INVALID", "each grid requires exactly one target row",
                split + "_targets",
            )
        if grids.shape[1:] != arrays["train_grids"].shape[1:]:
            raise CnnDatasetError(
                "DATASET_GRID_ALIGNMENT_INVALID", "all splits must share C/H/W grid dimensions",
                split + "_grids",
            )
        if targets.shape[1] != arrays["train_targets"].shape[1]:
            raise CnnDatasetError(
                "DATASET_TARGET_ALIGNMENT_INVALID", "all splits must share target count K",
                split + "_targets",
            )
    converted = {name: np.ascontiguousarray(values, dtype=np.float32)
                 for name, values in arrays.items()}
    for name, values in converted.items():
        if not np.isfinite(values).all():
            raise CnnDatasetError(
                "DATASET_VALUE_OUT_OF_RANGE", f"{name} is not finite after float32 conversion", name
            )
    data = CnnDataset(**converted)
    _check_binding(parameters, data)
    return data
