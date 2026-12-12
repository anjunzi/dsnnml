"""Bounded initial same-grid temporal-field input; no production registration."""

from __future__ import annotations

import math
import typing as _typing
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
from dsnnml.training.temporal_windows import TemporalWindowPlan, plan_temporal_splits


@dataclass(frozen=True)
class TemporalFieldDataset:
    times: np.ndarray
    snapshots: np.ndarray
    field_variables: _typing.Tuple[str, ...]
    point_ids: _typing.Tuple[str, ...]
    plans: _typing.Dict[str, TemporalWindowPlan]

    @property
    def flat_fields(self):
        return self.snapshots.reshape(len(self.times), -1)


def _names(values, name):
    if (not isinstance(values, (list, tuple)) or not values or any(
        not isinstance(value, str) or not value.strip() or value != value.strip() for value in values
    ) or len(set(values)) != len(values)):
        raise ValueError(f"{name} must contain unique nonempty trimmed strings")
    return tuple(values)


def load_temporal_field(path: Path, *, field_variables, point_ids, sequence_length,
                        stride=1, train_fraction=0.70, validation_fraction=0.15,
                        check=None):
    """Validate NPY headers before allocation; snapshot axes are T,P,V.

    Physical fields and times are floating point. The byte budget bounds the
    archive, not SVD workspace or training memory. No extraction or pickle use.
    """
    variables = _names(field_variables, "field_variables")
    points = _names(point_ids, "point_ids")
    required = {"times.npy", "snapshots.npy"}
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != 2 or set(archive.namelist()) != required:
            raise ValueError("temporal NPZ requires exactly times and snapshots, without duplicates")
        if sum(item.file_size for item in archive.infolist()) > MAX_TEMPORAL_BYTES:
            raise ValueError("temporal NPZ exceeds the 64 MiB uncompressed budget")
        for name in sorted(required):
            if check:
                check()
            member = archive.getinfo(name)
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("temporal NPZ supports NPY 1.0 and 2.0 only")
                if dtype.kind != "f" or dtype.itemsize not in (4, 8):
                    raise ValueError("temporal arrays must contain float32 or float64 values")
                if not shape or any(type(size) is not int or size <= 0 for size in shape):
                    raise ValueError("temporal arrays cannot have empty axes")
                expected = stream.tell() + math.prod(shape) * dtype.itemsize
                if expected > MAX_TEMPORAL_BYTES or expected != member.file_size:
                    raise ValueError("temporal NPY allocation disagrees with its member size or budget")
        arrays = {}
        for name in sorted(required):
            if check:
                check()
            with archive.open(name) as stream:
                arrays[name[:-4]] = np.lib.format.read_array(stream, allow_pickle=False)
    times, fields = arrays["times"], arrays["snapshots"]
    if times.ndim != 1 or fields.shape != (len(times), len(points), len(variables)):
        raise ValueError("snapshots must have shape (time, point_ids, field_variables)")
    plans = plan_temporal_splits(times, sequence_length=sequence_length, stride=stride,
                                 train_fraction=train_fraction, validation_fraction=validation_fraction)
    for start in range(0, len(fields), 256):
        if check:
            check()
        block = fields[start:start + 256]
        if not np.isfinite(block).all() or np.any(np.abs(block) > np.finfo(np.float32).max):
            raise ValueError("temporal snapshots must be finite and representable in float32")
    fields = np.ascontiguousarray(fields, dtype=np.float32)
    times = np.ascontiguousarray(times, dtype=np.float64)
    fields.setflags(write=False)
    times.setflags(write=False)
    return TemporalFieldDataset(times, fields, variables, points, plans)
