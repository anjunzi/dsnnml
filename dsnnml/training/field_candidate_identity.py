"""Bounded identities for condition-to-field windows, not candidate admission.

Dense labels are evaluation-only in the current FieldSurrogate trainer. POD,
RBF sample selection and scaling use all training rows; inherited training uses
only rows actually visited by condition/coarse-coefficient windows. Keep these
identities separate. The caller must pin bytes and freeze parent semantics.
"""

import hashlib
import json
import math

import numpy as np

MAX_FIELD_BYTES = 64 * 1024 * 1024
MAX_FIELD_WINDOWS = 100_000
_ARRAYS = ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords")
_KIND = "condition-field-windows-v1"


def _names(value, name):
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(item, str) or not item or item.strip() != item for item in value)
            or len(set(value)) != len(value)):
        raise ValueError(name + " must contain unique nonempty ordered names")
    return list(value)


def field_candidate_fingerprint(arrays, *, sequence_length, stride, condition_variables, field_variables,
                                check=lambda: None):
    """Return full, used-training, fit-source, spatial and split SHA-256 values.

    Accept canonical finite float32 arrays, matching the actual trainer's cast.
    No files, tensors, RNG, fitting, or expanded overlapping windows. This is an
    internal byte/window budget, not a process-memory or GPU-capacity guarantee.
    """
    if not isinstance(arrays, dict) or set(arrays) != set(_ARRAYS):
        raise ValueError("field identity requires five exact arrays")
    if any(not isinstance(arrays[name], np.ndarray) or arrays[name].ndim != 2
           or arrays[name].dtype.kind != "f" or arrays[name].dtype.itemsize != 4 for name in _ARRAYS):
        raise ValueError("field identity requires two-dimensional canonical float32 arrays")
    if sum(value.nbytes for value in arrays.values()) > MAX_FIELD_BYTES:
        raise ValueError("field identity byte budget exceeded")
    if type(sequence_length) is not int or sequence_length < 1 or type(stride) is not int or stride < 1:
        raise ValueError("field window length and stride must be positive integers")
    conditions = _names(condition_variables, "condition_variables")
    variables = _names(field_variables, "field_variables")
    rows, columns = arrays["conditions"].shape
    coarse, dense = arrays["coarse_coords"], arrays["dense_coords"]
    if (rows < 12 or columns != len(conditions) or coarse.shape[0] < 2 or dense.shape[0] < 2
            or coarse.shape[1] not in (2, 3) or dense.shape[1] != coarse.shape[1]
            or arrays["coarse_fields"].shape != (rows, len(coarse) * len(variables))
            or arrays["dense_fields"].shape != (rows, len(dense) * len(variables))):
        raise ValueError("field identity axes/shapes disagree")
    for value in arrays.values():
        check()
        if not np.isfinite(value).all():
            raise ValueError("field identity requires finite values")
    train_stop = math.floor(rows * .7)
    validation_stop = train_stop + math.floor(rows * .15)
    partitions = (("train", 0, train_stop), ("validation", train_stop, validation_stop), ("test", validation_stop, rows))
    plans = []
    for name, start, stop in partitions:
        count = (stop - start - sequence_length) // stride + 1
        if count < 1 or count > MAX_FIELD_WINDOWS:
            raise ValueError("field split must have 1..100000 complete windows")
        plans.append([name, start, stop, sequence_length, stride, count])
    axes = {"condition_variables": conditions, "field_variables": variables,
            "coarse_nodes": len(coarse), "dense_nodes": len(dense), "coordinate_dimensions": coarse.shape[1]}

    def digest(scope, metadata, values):
        result = hashlib.sha256(json.dumps([_KIND, scope, metadata], sort_keys=True,
                                          separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\0")
        for name, value in values:
            result.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode("utf-8") + b"\0")
            batch = max(1, (4 * 1024 * 1024) // max(1, value.shape[1] * 4))
            for start in range(0, len(value), batch):
                check()
                result.update(value[start:start + batch].astype("<f4", copy=False).tobytes(order="C"))
        return result.hexdigest()

    used = np.zeros(train_stop, dtype=np.bool_)
    for start in range(0, train_stop - sequence_length + 1, stride):
        check()
        used[start:start + sequence_length] = True
    spatial = [(name, arrays[name]) for name in ("coarse_coords", "dense_coords")]
    fit = [(name, arrays[name][:train_stop]) for name in ("conditions", "coarse_fields")] + spatial
    used_indices = np.flatnonzero(used)
    training = [(name, arrays[name][used_indices]) for name in ("conditions", "coarse_fields")]
    return {"kind": _KIND,
            "sha256": digest("full", {"axes": axes, "plans": plans}, [(name, arrays[name]) for name in _ARRAYS]),
            "training_sha256": digest("used_training", {"axes": axes, "plan": plans[0]}, training),
            "fit_sha256": digest("fit_source", {"axes": axes, "rows": train_stop}, fit),
            "spatial_sha256": digest("ordered_coordinates", axes, spatial),
            "split_sha256": digest("partitions", plans, [])}
