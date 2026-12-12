"""Shared ``grid-supervised-v1`` contract and bounded disk-backed reader.

Splits and grid axes are supplied by the data owner. This loader does not split,
pad, interpolate or reorder grid axes, and does not establish source independence.
"""

from __future__ import annotations

import logging
import math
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
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.cnn_geometry import ALL_AXES, AXIS_FIELDS, spatial_dimension, spatial_shape

MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
_CHUNK_ELEMENTS = 262144
_LOGGER = logging.getLogger(__name__)
_SPLITS = ("train", "validation", "test")
_NAMES = tuple(split + suffix for split in _SPLITS for suffix in ("_grids", "_targets"))


def _chunks(values: np.ndarray, check: _typing.Union[_typing.Callable[[], None], None] = None):
    """Bound working arrays by element count, including unusually large grids."""
    iterator = np.nditer(
        values, flags=["external_loop", "buffered", "zerosize_ok"],
        op_flags=["readonly"], order="C", buffersize=_CHUNK_ELEMENTS,
    )
    for batch in iterator:
        if check is not None:
            check()
        # nditer may skip buffering a contiguous operand; explicitly slice it.
        for start in range(0, batch.size, _CHUNK_ELEMENTS):
            if check is not None:
                check()
            yield batch[start : start + _CHUNK_ELEMENTS]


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
    def spatial_shape(self) -> tuple:
        return tuple(self.train_grids.shape[2:])

    @property
    def grid_height(self) -> int:
        if len(self.spatial_shape) < 2:
            raise ValueError("one-dimensional CNN has no grid_height")
        return int(self.spatial_shape[-2])

    @property
    def grid_width(self) -> int:
        if len(self.spatial_shape) < 2:
            raise ValueError("one-dimensional CNN has no grid_width")
        return int(self.spatial_shape[-1])

    def training_statistics(
        self, cancellation_check: _typing.Union[_typing.Callable[[], None], None] = None,
    ) -> _typing.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Train-only two-pass population moments, bounded even for one large grid.

        Float64 accumulation avoids E[x*x]-E[x]**2 cancellation. Conversion to
        float32 and the near-zero scale rule match the production contract.
        This changes reduction order versus the historical eager NumPy std.
        """
        def statistics(values):
            means, scales = [], []
            for index in range(values.shape[1]):
                channel = values[:, index]
                total = 0.0
                for batch in _chunks(channel, cancellation_check):
                    total += float(np.sum(batch, dtype=np.float64))
                mean = total / channel.size
                variance = 0.0
                for batch in _chunks(channel, cancellation_check):
                    centered = batch.astype(np.float64)
                    centered -= mean
                    np.square(centered, out=centered)
                    variance += float(centered.sum())
                std = math.sqrt(variance / channel.size)
                means.append(mean)
                scales.append(1.0 if std < 1e-6 else std)
            return np.asarray(means, dtype=np.float32), np.asarray(scales, dtype=np.float32)

        result = (*statistics(self.train_grids), *statistics(self.train_targets))
        if not all(np.isfinite(values).all() for values in result):
            raise ValueError("CNN training normalization is not finite")
        return result


class CnnDatasetError(ValueError):
    """A file or model binding violates the shared grid data contract."""

    def __init__(
        self, code: str, message: str, field: str = "", category: str = "data_quality"
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.category = category


def _read_arrays(
    path: Path, *, output_dir: _typing.Union[Path, None] = None, mapped: _typing.Union[_typing.List[np.memmap], None] = None,
    check: _typing.Union[_typing.Callable[[], None], None] = None,
) -> _typing.Dict[str, np.ndarray]:
    """Check exact archive members and declared allocation sizes before loading."""
    required = {name + ".npy" for name in _NAMES}
    try:
        with zipfile.ZipFile(io_path(path)) as archive:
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
                if check is not None:
                    check()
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
            if output_dir is not None:
                _require_disk_space(output_dir, sum(item.file_size for item in archive.infolist()))
            for name in _NAMES:
                with archive.open(name + ".npy") as source:
                    if output_dir is None:
                        arrays[name] = np.lib.format.read_array(source, allow_pickle=False)
                    else:
                        target = output_dir / (name + ".npy")
                        with target.open("wb") as output:
                            while True:
                                if check is not None:
                                    check()
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                output.write(chunk)
                        values = np.load(target, mmap_mode="r", allow_pickle=False)
                        assert isinstance(values, np.memmap)
                        assert mapped is not None
                        mapped.append(values)
                        arrays[name] = values
            return arrays
    except (CnnDatasetError, CancellationRequested):
        raise
    except (OSError, TypeError, ValueError, KeyError, EOFError, RuntimeError,
            MemoryError, zipfile.BadZipFile) as exc:
        raise CnnDatasetError("DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact") from exc


def _check_binding(parameters: _typing.Union[_typing.Dict[str, Any], None], data: CnnDataset) -> None:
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
    dimension = spatial_dimension(parameters)
    if (ALL_AXES - set(AXIS_FIELDS[dimension])) & set(parameters):
        raise CnnDatasetError("DATASET_VALIDATION_PARAMETER_INVALID", "CNN contains incompatible grid axes", "parameters", "training_fit")
    if dimension != len(data.spatial_shape):
        raise CnnDatasetError("DATASET_GRID_SHAPE_INVALID", "CNN dimension differs from dataset", "parameters", "training_fit")
    if dimension != 2:
        try:
            spatial_shape(parameters)
        except ValueError as exc:
            raise CnnDatasetError("DATASET_VALIDATION_PARAMETER_INVALID", str(exc), "parameters", "training_fit") from exc
    for name, size in zip(AXIS_FIELDS[dimension], data.spatial_shape):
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


def load_cnn_dataset(path: Path, parameters: _typing.Union[_typing.Dict[str, Any], None] = None) -> CnnDataset:
    """Read exactly six NPY v1/v2 arrays; all uncompressed members total <=256 MiB.

    Compatibility helper owning its arrays; jobs and preflight use
    open_cnn_dataset. The archive limit is not a training RSS/VRAM guarantee.
    """
    arrays = _read_arrays(path)
    return _validated_dataset(arrays, parameters)


def _validated_dataset(
    arrays: _typing.Dict[str, np.ndarray], parameters: _typing.Union[_typing.Dict[str, Any], None],
    *, output_dir: _typing.Union[Path, None] = None, mapped: _typing.Union[_typing.List[np.memmap], None] = None,
    check: _typing.Union[_typing.Callable[[], None], None] = None,
) -> CnnDataset:
    limit = np.finfo(np.float32).max
    for name, values in arrays.items():
        if values.dtype.kind not in "iuf":
            raise CnnDatasetError(
                "DATASET_ARRAY_NOT_REAL_NUMERIC", f"{name} must be real numeric data", name
            )
        for batch in _chunks(values, check):
            if not np.isfinite(batch).all():
                raise CnnDatasetError(
                    "DATASET_NON_FINITE_VALUE", f"{name} contains NaN or infinite values", name
                )
            if batch.min() < -limit or batch.max() > limit:
                raise CnnDatasetError(
                    "DATASET_VALUE_OUT_OF_RANGE", f"{name} exceeds the finite float32 range", name
                )
    dimension = spatial_dimension(parameters or {})
    for split in _SPLITS:
        grids, targets = arrays[split + "_grids"], arrays[split + "_targets"]
        if (
            grids.ndim != dimension + 2 or grids.shape[0] < 2 or grids.shape[1] < 1
            or any(size < 2 for size in grids.shape[2:])
        ):
            raise CnnDatasetError(
                "DATASET_GRID_SHAPE_INVALID",
                f"{split}_grids requires {dimension} spatial axes, N>=2, C>=1, spatial axes>=2",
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
    converted = {}
    for name, values in arrays.items():
        if output_dir is None:
            target = np.ascontiguousarray(values, dtype=np.float32)
        elif values.dtype == np.dtype(np.float32) and values.flags.c_contiguous:
            target = values
        else:
            _require_disk_space(output_dir, values.size * 4 + 4096)
            target = np.lib.format.open_memmap(
                output_dir / (name + ".converted.npy"), mode="w+", dtype=np.float32,
                shape=values.shape,
            )
            assert mapped is not None
            mapped.append(target)
            flat = target.reshape(-1)
            offset = 0
            for batch in _chunks(values, check):
                flat[offset : offset + len(batch)] = batch
                offset += len(batch)
            target.flush()
            target.flags.writeable = False
        converted[name] = target
    data = CnnDataset(**converted)
    _check_binding(parameters, data)
    return data


def _require_disk_space(directory: Path, needed: int) -> None:
    if shutil.disk_usage(directory).free < needed:
        raise CnnDatasetError(
            "DATASET_ARTIFACT_UNREADABLE",
            f"insufficient temporary disk space: need at least {needed} additional bytes",
            "artifact",
        )


@contextmanager
def open_cnn_dataset(
    path: Path, parameters: _typing.Union[_typing.Dict[str, Any], None] = None, *, workspace: _typing.Union[Path, None] = None,
    cancellation_check: _typing.Union[_typing.Callable[[], None], None] = None,
) -> _typing.Iterator[CnnDataset]:
    """Read six bounded NPY members into read-only float32 C-order memory maps.

    Arrays may only be used inside the context. The caller must copy a batch
    before handing it to a mutable tensor API. Extraction, validation and
    conversion are cancellable; scratch needs source NPYs plus conversion copies.
    Mapping pages, training batches and model activations are not RSS-bounded.
    Killed processes can leave scratch under the job retention policy.
    """
    mapped: _typing.List[np.memmap] = []
    directory = None
    try:
        try:
            if workspace is not None:
                workspace = io_path(workspace)
                workspace.mkdir(parents=True, exist_ok=True)
            directory = io_path(tempfile.mkdtemp(prefix="cnn-data-", dir=workspace))
            arrays = _read_arrays(
                path, output_dir=directory, mapped=mapped, check=cancellation_check,
            )
            data = _validated_dataset(
                arrays, parameters, output_dir=directory, mapped=mapped, check=cancellation_check,
            )
        except CnnDatasetError:
            raise
        except OSError as exc:
            raise CnnDatasetError("DATASET_ARTIFACT_UNREADABLE", str(exc), "artifact") from exc
        yield data
    finally:
        for values in reversed(mapped):
            values._mmap.close()
        if directory is not None:
            try:
                shutil.rmtree(directory)
            except OSError as exc:
                _LOGGER.warning("CNN data cleanup failed for %s: %s", directory, exc)
