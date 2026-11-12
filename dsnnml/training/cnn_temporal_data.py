"""One immutable NPZ read, strict trajectory splits, lazy window indexing."""

import copy
import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.domain.cnn_temporal import CONTRACT, MAX_BYTES, MAX_FRAMES, temporal_parameters

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class GridSequenceData:
    grids: np.ndarray
    targets: np.ndarray
    times: np.ndarray
    trajectory_ids: np.ndarray
    split: np.ndarray
    target_indices: dict
    parameters: dict
    file_sha256: str
    identity: str

    def window(self, split, index):
        indices = self.target_indices[split]
        if type(index) is not int or not 0 <= index < len(indices):
            raise IndexError("window index out of range")
        target = int(indices[index])
        length = self.parameters["sequence_length"]
        return self.grids[target - length:target], self.targets[target]

    def target_statistics(self):
        # Only labels actually used by train windows. No validation/test fit.
        values = self.targets[self.target_indices["train"]].astype(np.float64)
        mean, scale = values.mean(axis=0), values.std(axis=0)
        scale[scale < 1e-6] = 1.
        return mean.astype(np.float32), scale.astype(np.float32)

    def report(self):
        return {"contract_id": CONTRACT, "dataset_identity": self.identity,
                "file_sha256": self.file_sha256, "frames": len(self.times),
                "trajectories": int(len(np.unique(self.trajectory_ids))),
                "grids_shape": list(self.grids.shape), "targets_shape": list(self.targets.shape),
                "window_counts": {name: len(rows) for name, rows in self.target_indices.items()},
                "parameters": copy.deepcopy(self.parameters), "prediction_horizon_steps": 1,
                "history_target_crosses_split": False, "history_target_crosses_trajectory": False,
                "encoder_data_independence_verified": False, "production_ready": False}


def load_grid_sequence(path, parameters, *, expected_sha256=None):
    params = temporal_parameters(parameters)
    path = Path(path)
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("CNN temporal input must be a local file within 64 MiB")
    # Hash and parse exactly the same bytes, not a second mutable file read.
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("CNN temporal input exceeds its bounded file budget")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("CNN temporal dataset checksum mismatch")
    required = {key + ".npy" for key in ("grids", "targets", "times", "trajectory_ids", "split")}
    arrays = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if len(archive.namelist()) != 5 or set(archive.namelist()) != required:
            raise ValueError("CNN temporal NPZ requires exactly grids/targets/times/trajectory_ids/split without duplicates")
        if sum(m.file_size for m in archive.infolist()) > MAX_BYTES:
            raise ValueError("CNN temporal uncompressed data exceeds 64 MiB")
        for name in sorted(required):
            member = archive.getinfo(name)
            if member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("CNN temporal NPZ uses unsupported encryption/compression")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("only NPY 1.0/2.0 headers are supported")
                if (not shape or any(type(n) is not int or n <= 0 for n in shape) or shape[0] > MAX_FRAMES
                        or fortran):
                    raise ValueError("CNN temporal arrays require nonempty C-order axes and <=100000 frames")
                valid_type = ((dtype.kind == "i" and dtype.itemsize == 8) if name == "trajectory_ids.npy" else
                              (dtype == np.dtype("uint8")) if name == "split.npy" else
                              (dtype.kind == "f" and dtype.itemsize in (4, 8)))
                if not valid_type or stream.tell() + math.prod(shape) * dtype.itemsize != member.file_size:
                    raise ValueError("CNN temporal NPY dtype/header allocation is invalid")
        # Header and member budgets checked for all arrays before allocation.
        for name in sorted(required):
            with archive.open(name) as stream:
                arrays[name[:-4]] = np.lib.format.read_array(stream, allow_pickle=False)
    times, grids, targets = arrays["times"], arrays["grids"], arrays["targets"]
    ids, split = arrays["trajectory_ids"], arrays["split"]
    count = len(times)
    if (times.shape != (count,) or ids.shape != (count,) or split.shape != (count,)
            or grids.shape != (count, len(params["input_variables"]), *spatial_shape(params))
            or targets.shape != (count, len(params["target_variables"]))):
        raise ValueError("CNN temporal array axes disagree with declared variables/grid")
    if not np.isfinite(times).all() or (ids < 0).any() or not np.isin(split, [0, 1, 2]).all():
        raise ValueError("CNN temporal times/trajectory IDs/split codes are invalid")
    for name, values in (("grids", grids), ("targets", targets)):
        if not np.isfinite(values).all() or np.any(np.abs(values) > np.finfo(np.float32).max):
            raise ValueError(name + " must be finite and representable as float32")
    times = times.astype(np.float64)
    trajectories = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, count]
    if len(set(int(ids[start]) for start in trajectories[:-1])) != len(trajectories) - 1:
        raise ValueError("a trajectory ID may not reappear in a later block")
    rows = {name: [] for name in SPLITS}
    length, stride = params["sequence_length"], params["stride"]
    for start, stop in zip(trajectories[:-1], trajectories[1:]):
        steps = np.diff(times[start:stop])
        if (not np.isfinite(steps).all() or not (steps > 0).all()
                or not np.allclose(steps, params["sample_period_seconds"], rtol=1e-6, atol=0)):
            raise ValueError("each trajectory must have strictly increasing regularly sampled seconds")
        if (np.diff(split[start:stop].astype(np.int16)) < 0).any():
            raise ValueError("split order may not go backwards within a trajectory")
        boundaries = np.r_[start, np.flatnonzero(split[start + 1:stop] != split[start:stop - 1]) + start + 1, stop]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            if right - left <= length:
                raise ValueError("every trajectory/split segment needs at least sequence_length+1 frames")
            rows[SPLITS[int(split[left])]].extend(range(int(left) + length, int(right), stride))
    if any(not indices for indices in rows.values()):
        raise ValueError("train, validation and test must each contain at least one complete window")
    arrays.update(grids=np.ascontiguousarray(grids, dtype=np.float32), targets=np.ascontiguousarray(targets, dtype=np.float32), times=times)
    rows = {name: np.asarray(indices, dtype=np.int64) for name, indices in rows.items()}
    for value in [*arrays.values(), *rows.values()]:
        value.setflags(write=False)
    identity = hashlib.sha256(json.dumps({"contract": CONTRACT, "file_sha256": digest, "parameters": params},
                              sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return GridSequenceData(**arrays, parameters=params, target_indices=rows, file_sha256=digest, identity=identity)
