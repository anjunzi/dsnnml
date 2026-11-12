"""Bounded identities for condition-to-field windows, not candidate admission.

Dense labels are evaluation-only in the current FieldSurrogate trainer. POD,
RBF sample selection and scaling use all training rows; inherited training uses
only rows actually visited by condition/coarse-coefficient windows. Keep these
identities separate. The caller must pin bytes and freeze parent semantics.
"""

import hashlib
import json
import re

import numpy as np

from dsnnml.domain.field_geometry import MAX_FIELD_BYTES, field_sequence_plans
from dsnnml.domain.field_geometry import MAX_FIELD_WINDOWS as MAX_FIELD_WINDOWS

_ARRAYS = ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords")
_KIND = "condition-field-windows-v1"


def _begin(scope, metadata):
    return hashlib.sha256(json.dumps([_KIND, scope, metadata], sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\0")


def _digest(scope, metadata, values, check):
    result = _begin(scope, metadata)
    for name, value in values:
        result.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode("utf-8") + b"\0")
        batch = max(1, (4 * 1024 * 1024) // max(1, value.shape[1] * 4))
        for start in range(0, len(value), batch):
            check()
            result.update(value[start:start + batch].astype("<f4", copy=False).tobytes(order="C"))
    return result.hexdigest()


def field_coordinate_identity(coarse, dense, *, condition_variables, field_variables, check=lambda: None):
    """Bind ordered physical coordinates and semantic axes without field arrays."""
    conditions, variables = _names(condition_variables, "condition_variables"), _names(field_variables, "field_variables")
    if (any(not isinstance(value, np.ndarray) or value.ndim != 2 or value.dtype.kind != "f"
            or value.dtype.itemsize != 4 or value.shape[0] < 2 or value.shape[1] not in (2, 3) for value in (coarse, dense))
            or coarse.shape[1] != dense.shape[1] or coarse.nbytes + dense.nbytes > MAX_FIELD_BYTES):
        raise ValueError("invalid canonical field coordinates")
    check()
    if not np.isfinite(coarse).all() or not np.isfinite(dense).all():
        raise ValueError("field coordinates must be finite")
    axes = {"condition_variables": conditions, "field_variables": variables,
            "coarse_nodes": len(coarse), "dense_nodes": len(dense), "coordinate_dimensions": coarse.shape[1]}
    return _digest("ordered_coordinates", axes, [("coarse_coords", coarse), ("dense_coords", dense)], check)


def _plans(rows, sequence_length, stride):
    return field_sequence_plans(rows, sequence_length, stride, max_windows=MAX_FIELD_WINDOWS)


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
    plans = _plans(rows, sequence_length, stride)
    train_stop = plans[0][2]
    axes = {"condition_variables": conditions, "field_variables": variables,
            "coarse_nodes": len(coarse), "dense_nodes": len(dense), "coordinate_dimensions": coarse.shape[1]}

    def digest(scope, metadata, values):
        return _digest(scope, metadata, values, check)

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


def field_training_evidence(arrays, *, sequence_length, stride, condition_variables, field_variables, check=lambda: None):
    """Describe the actual ordinary trainer inputs, not a reconstructed history."""
    identity = field_candidate_fingerprint(arrays, sequence_length=sequence_length, stride=stride,
        condition_variables=condition_variables, field_variables=field_variables, check=check)
    return {"schema": "condition-field-training-v1", "dataset_fingerprint": identity,
            "rows": len(arrays["conditions"]), "sequence_length": sequence_length, "stride": stride,
            "condition_variables": list(condition_variables), "field_variables": list(field_variables),
            "coarse_nodes": len(arrays["coarse_coords"]), "dense_nodes": len(arrays["dense_coords"]),
            "coordinate_dimensions": arrays["coarse_coords"].shape[1],
            "normalization_policy": "all_training_rows_sample_std_clamped_1e-6",
            "training_objective": "physical_pod_coefficient_window_mse",
            "evaluation_mode": "continuous_test_zero_initial_state"}


def validate_field_training_evidence(evidence, config, *, stride):
    """Check evidence structure and model binding, not file or physical origin.

    A service-owned pinned producer establishes authenticity; this function does
    not infer missing evidence from an old snapshot, nor grant candidate access.
    """
    keys = {"schema", "dataset_fingerprint", "rows", "sequence_length", "stride", "condition_variables",
            "field_variables", "coarse_nodes", "dense_nodes", "coordinate_dimensions", "normalization_policy",
            "training_objective", "evaluation_mode"}
    if (not isinstance(evidence, dict) or set(evidence) != keys or evidence["schema"] != "condition-field-training-v1"
            or evidence["normalization_policy"] != "all_training_rows_sample_std_clamped_1e-6"
            or evidence["training_objective"] != "physical_pod_coefficient_window_mse"
            or evidence["evaluation_mode"] != "continuous_test_zero_initial_state"
            or not isinstance(config, dict)):
        raise ValueError("invalid FieldSurrogate training evidence")
    variables = _names(evidence["field_variables"], "field_variables")
    conditions = _names(evidence["condition_variables"], "condition_variables")
    if (any(type(evidence[key]) is not int or evidence[key] < 2 for key in ("coarse_nodes", "dense_nodes"))
            or any(type(config.get(key)) is not int or config[key] < 1
                   for key in ("seq_len", "cond_dim", "n_vars", "coarse_dim", "dense_dim", "coord_dim"))
            or type(evidence["coordinate_dimensions"]) is not int or evidence["coordinate_dimensions"] not in (2, 3)
            or type(stride) is not int or evidence["stride"] != stride
            or evidence["sequence_length"] != config.get("seq_len")
            or conditions != config.get("cond_variables") or variables != config.get("field_variables")
            or len(conditions) != config.get("cond_dim") or len(variables) != config.get("n_vars")
            or evidence["coarse_nodes"] * len(variables) != config.get("coarse_dim")
            or evidence["dense_nodes"] * len(variables) != config.get("dense_dim")
            or evidence["coordinate_dimensions"] != config.get("coord_dim")):
        raise ValueError("FieldSurrogate evidence axes/window disagree with configuration")
    plans = _plans(evidence["rows"], evidence["sequence_length"], evidence["stride"])
    count = evidence["rows"] * (len(conditions) + (evidence["coarse_nodes"] + evidence["dense_nodes"]) * len(variables))
    count += (evidence["coarse_nodes"] + evidence["dense_nodes"]) * evidence["coordinate_dimensions"]
    if count * 4 > MAX_FIELD_BYTES:
        raise ValueError("FieldSurrogate evidence canonical arrays exceed byte budget")
    identity = evidence["dataset_fingerprint"]
    hashes = {"sha256", "training_sha256", "fit_sha256", "spatial_sha256", "split_sha256"}
    if (not isinstance(identity, dict) or set(identity) != hashes | {"kind"} or identity["kind"] != _KIND
            or any(not isinstance(identity[key], str) or re.fullmatch("[0-9a-f]{64}", identity[key]) is None for key in hashes)
            or identity["split_sha256"] != _begin("partitions", plans).hexdigest()):
        raise ValueError("invalid FieldSurrogate training fingerprint")
    return plans[0][2]
