"""Prepare aligned modal targets from one fixed POD; never fit or load pickle."""

import hashlib
import json

import torch

from dsnnml.domain.modal_parameters import modal_dimensions_valid
from dsnnml.models.reduction.pod import PODReducer


def prepare_modal_supervision(pod, snapshots, *, n_low):
    """Return owned CPU tensors and numeric evidence, not provenance certification.

    All retained POD modes after n_low are targets. The caller must fit the POD
    on training data only and bind its artifact/field ordering separately.
    """
    if not isinstance(pod, PODReducer) or type(n_low) is not int:
        raise ValueError("requires a PODReducer and integer n_low")
    tensors = (pod.basis, pod.field_mean, snapshots)
    if any(not isinstance(t, torch.Tensor) or t.device.type != "cpu"
           or t.dtype not in (torch.float32, torch.float64) or t.layout != torch.strided for t in tensors):
        raise ValueError("modal data requires dense CPU float32/float64 tensors")
    basis, mean, fields = tensors
    if basis.ndim != 2 or mean.ndim != 1 or fields.ndim != 2:
        raise ValueError("basis/mean/snapshots ranks must be 2/1/2")
    dimension, rank = basis.shape
    if (not 1 <= fields.shape[0] <= 65536 or not modal_dimensions_valid(n_low, rank, dimension)
            or mean.shape[0] != dimension or fields.shape[1] != dimension
            or sum(t.numel() for t in tensors) > 2000000):
        raise ValueError("modal dimensions or bounded tensor budget invalid")
    basis, mean, fields = [t.detach().to(dtype=torch.float64, copy=True) for t in tensors]
    if any(not torch.isfinite(t).all() for t in (basis, mean, fields)):
        raise ValueError("modal tensors must be finite")
    if not torch.allclose(basis.T @ basis, torch.eye(rank, dtype=torch.float64), rtol=1e-5, atol=1e-5):
        raise ValueError("POD basis must have orthonormal ordered columns")
    coefficients = (fields - mean) @ basis
    as_float = coefficients.to(torch.float32)
    if not torch.isfinite(as_float).all():
        raise ValueError("modal coefficients must be representable as finite float32")

    def digest(value):
        header = json.dumps(list(value.shape), separators=(",", ":")).encode("ascii")
        return hashlib.sha256(header + b"\0" + value.contiguous().numpy().astype("<f8").tobytes()).hexdigest()

    evidence = dict(contract="modal-supervision-v1", basis_sha256=digest(basis), mean_sha256=digest(mean),
                    snapshots_sha256=digest(fields), n_samples=fields.shape[0], field_dim=dimension,
                    n_low=n_low, n_high=rank - n_low, input_mode_range=[0, n_low],
                    target_mode_range=[n_low, rank], coefficient_dtype="float32",
                    projection_dtype="float64", provenance_verified=False, independent_holdout_verified=False)
    encoded = json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    evidence["identity_sha256"] = hashlib.sha256(encoded).hexdigest()
    return as_float[:, :n_low].clone(), as_float[:, n_low:].clone(), evidence


def prepare_modal_partitions(pod, snapshots, *, n_low, train_rows, validation_rows, holdout_rows):
    """Explicit disjoint exhaustive physical rows; no shuffle, fitting or inference of splits."""
    if not isinstance(snapshots, torch.Tensor) or snapshots.ndim != 2:
        raise ValueError("snapshots must be a matrix")
    partitions = dict(train=train_rows, validation=validation_rows, holdout=holdout_rows)
    count = snapshots.shape[0]
    seen = set()
    for name, rows in partitions.items():
        if (not isinstance(rows, list) or not rows or len(rows) > count
                or any(type(row) is not int or not 0 <= row < count for row in rows)
                or len(set(rows)) != len(rows) or seen.intersection(rows)):
            raise ValueError("modal partitions require nonempty disjoint unique row indices: " + name)
        seen.update(rows)
    if len(seen) != count:
        raise ValueError("modal partitions must cover every snapshot exactly once")
    low, high, evidence = prepare_modal_supervision(pod, snapshots, n_low=n_low)
    owned = {name: list(rows) for name, rows in partitions.items()}
    identity = dict(contract="modal-partition-v1", supervision=evidence, rows=owned,
                    row_disjointness_verified=True, pod_fit_partition_verified=False,
                    independent_holdout_verified=False)
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    identity["identity_sha256"] = hashlib.sha256(encoded).hexdigest()
    return {name: (low[rows].clone(), high[rows].clone()) for name, rows in owned.items()}, identity
