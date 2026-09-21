"""Pinned bounded field arrays for internal GNN candidate admission/evaluation.

This eager reader is not streaming training, a hard RSS cap or evidence of data
source independence. Public GNN candidates remain separately gated.
"""

import hashlib
import math
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from dsnnml.domain.candidate_assessment import validate_assessment_artifact
from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint

MAX_DATA_BYTES = 256 * 1024 * 1024
MAX_ROWS = 100000
MAX_GRAPH_NODES = 2048
_NAMES = ("conditions", "fields")


@dataclass(frozen=True)
class GnnCandidateData:
    conditions: np.ndarray
    fields: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    holdout: np.ndarray


def _digest(path, check):
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as source:
        while True:
            check("gnn_candidate_data_hash")
            block = source.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_DATA_BYTES:
                raise ValueError("GNN candidate file exceeds size budget")
            digest.update(block)
    return digest.hexdigest()


def _read_arrays(path, parameters, check):
    """Validate both NPY declarations and aggregate allocations before decoding."""
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(name + ".npy" for name in _NAMES):
            raise ValueError("GNN candidate NPZ must contain exactly conditions.npy and fields.npy")
        if sum(entry.file_size for entry in archive.infolist()) > MAX_DATA_BYTES:
            raise ValueError("GNN candidate expanded archive exceeds size budget")
        shapes, canonical_bytes = {}, 0
        for name in _NAMES:
            check("gnn_candidate_data_header")
            entry = archive.getinfo(name + ".npy")
            with archive.open(entry) as source:
                version = np.lib.format.read_magic(source)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(source)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(source)
                else:
                    raise ValueError("GNN candidate requires NPY 1.0 or 2.0")
                width = (len(parameters["condition_variables"]) if name == "conditions"
                         else parameters["n_rings"] * parameters["n_sectors"] * parameters["n_vars"])
                if (dtype.kind not in "iuf" or len(shape) != 2
                        or any(type(size) is not int or size < 1 for size in shape)
                        or not 4 <= shape[0] <= MAX_ROWS or shape[1] != width):
                    raise ValueError("invalid GNN candidate array declaration: " + name)
                if source.tell() + math.prod(shape) * dtype.itemsize != entry.file_size:
                    raise ValueError("GNN candidate NPY declaration does not match member size")
                canonical_bytes += math.prod(shape) * 4
                shapes[name] = shape
        if shapes["conditions"][0] != shapes["fields"][0]:
            raise ValueError("GNN candidate arrays must have matching rows")
        if canonical_bytes > MAX_DATA_BYTES:
            raise ValueError("GNN candidate float32 arrays exceed size budget")
        arrays = []
        for name in _NAMES:
            check("gnn_candidate_data_read")
            with archive.open(name + ".npy") as source:
                raw = np.lib.format.read_array(source, allow_pickle=False)
            values = np.empty(shapes[name], dtype=np.float32)
            step = max(1, 262144 // shapes[name][1])
            for start in range(0, len(raw), step):
                check("gnn_candidate_data_convert")
                block = raw[start:start + step]
                with np.errstate(over="ignore", invalid="ignore"):
                    values[start:start + step] = block
                if not np.isfinite(block).all() or not np.isfinite(values[start:start + step]).all():
                    raise ValueError("GNN candidate requires finite float32 arrays")
            del raw
            values.setflags(write=False)
            arrays.append(values)
        return arrays


@contextmanager
def open_gnn_candidate_data(value, parameters, *, check=lambda point: None):
    """Yield (pinned ArtifactRef, canonical arrays/indices, computed fingerprint).

    Requires resolved training/split parameters; uses a private Torch generator
    to match ordinary GNN splitting without consuming global RNG. No POD fitting.
    Archives are read in place without extracting members or creating files.
    """
    import torch

    if not isinstance(parameters, dict):
        raise ValueError("GNN candidate requires resolved parameters")
    if (any(type(parameters.get(key)) is not int or parameters[key] < 1
            for key in ("n_rings", "n_sectors", "n_vars"))
            or any(not isinstance(parameters.get(key), list) for key in ("condition_variables", "field_variables"))):
        raise ValueError("GNN candidate requires resolved topology and variable lists")
    ref = validate_assessment_artifact(value, parameters, "GNNTopologyModel")
    if parameters["n_rings"] * parameters["n_sectors"] > MAX_GRAPH_NODES:
        raise ValueError("GNN candidate topology exceeds node budget")
    ratios = [parameters.get(key) for key in ("train_ratio", "val_ratio", "test_ratio")]
    seed = parameters.get("split_seed")
    if (any(type(ratio) not in (int, float) or not 0 < ratio < 1 for ratio in ratios)
            or not math.isclose(sum(ratios), 1., rel_tol=0., abs_tol=1e-9)
            or type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("GNN candidate requires valid split ratios and split_seed")
    path = ref.local_path(verify_checksum=False)
    if path is None or not path.is_file() or path.suffix.lower() != ".npz" or path.stat().st_size > MAX_DATA_BYTES:
        raise ValueError("GNN candidate requires a bounded local NPZ")
    expected = ref.checksum[7:].lower()
    if _digest(path, check) != expected:
        raise ValueError("GNN candidate dataset checksum mismatch")
    conditions, fields = _read_arrays(path, parameters, check)
    count = len(conditions)
    train_count, validation_count = int(count * ratios[0]), int(count * ratios[1])
    if train_count < 2 or validation_count < 1 or count - train_count - validation_count < 1:
        raise ValueError("GNN candidate split requires 2 train, 1 validation and 1 holdout rows")
    check("gnn_candidate_data_split")
    indices = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).numpy()
    indices.setflags(write=False)
    data = GnnCandidateData(conditions, fields, indices[:train_count], indices[train_count:train_count + validation_count],
                            indices[train_count + validation_count:])
    fingerprint = gnn_dataset_fingerprint(conditions, fields, data.train, data.validation, data.holdout,
                                          check=lambda: check("gnn_candidate_data_fingerprint"))
    if _digest(path, check) != expected:
        raise ValueError("GNN candidate dataset changed during loading")
    yield ref, data, fingerprint
    if _digest(path, check) != expected:
        raise ValueError("GNN candidate dataset changed during use")
