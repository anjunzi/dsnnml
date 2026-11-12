"""Bounded immutable NPZ admission for modal supervision, without training."""

import copy

import torch

from dsnnml.models.reduction.pod import PODReducer, PODReducerConfig
from dsnnml.models.reduction.pod_projection_artifact import _coordinates, _text
from dsnnml.service.pod_projection_execution import _numeric_npz, _read, _reference
from dsnnml.training.modal_data import prepare_modal_partitions

_LIMIT = 32 * 1024 * 1024
_MEMBERS = dict(basis=2, mean=1, snapshots=2, train_rows=1, validation_rows=1, holdout_rows=1)


def load_modal_dataset(artifact, *, n_low):
    """Return frozen numeric inputs and evidence; no pickle, SVD or file writes."""
    ref = _reference(artifact, "dataset", "npz")
    metadata = ref.metadata
    if (set(metadata) != {"contract_id", "basis_version", "coordinate_frame", "fields"}
            or metadata["contract_id"] != "modal-supervision-npz-v1"):
        raise ValueError("modal dataset metadata contract mismatch")
    _text(metadata["basis_version"])
    _text(metadata["coordinate_frame"])
    raw = _read(ref, _LIMIT)
    arrays = _numeric_npz(raw, _MEMBERS, byte_limit=_LIMIT, element_limit=2000000,
                          axis_limit=65536, preserve_dtype=True)
    for name in ("basis", "mean", "snapshots"):
        if arrays[name].dtype.kind != "f" or arrays[name].dtype.itemsize not in (4, 8):
            raise ValueError("modal basis, mean and snapshots require float32/float64")
    dimension, rank = arrays["basis"].shape
    if not 1 <= dimension <= 4096 or not 2 <= rank <= min(dimension, 512):
        raise ValueError("modal basis dimensions exceed contract")
    _coordinates(metadata["fields"], dimension)
    rows = {}
    for name in ("train_rows", "validation_rows", "holdout_rows"):
        if arrays[name].dtype.kind not in "iu":
            raise ValueError("modal partition arrays require integer dtype")
        rows[name] = arrays[name].tolist()
    pod = PODReducer(PODReducerConfig(dimension, rank)).double()
    pod.basis = torch.from_numpy(arrays["basis"].astype("float64"))
    pod.field_mean = torch.from_numpy(arrays["mean"].astype("float64"))
    snapshots = torch.from_numpy(arrays["snapshots"].astype("float64"))
    _, identity = prepare_modal_partitions(pod, snapshots, n_low=n_low, **rows)
    if _read(ref, _LIMIT) != raw:
        raise ValueError("modal dataset changed during admission")
    evidence = dict(artifact_id=ref.artifact_id, version=ref.version, checksum=ref.checksum,
                    metadata=copy.deepcopy(metadata), numeric_identity=identity,
                    size_bytes=len(raw), pod_fit_partition_verified=False)
    return pod, snapshots, rows, evidence


def train_modal_dataset(artifact, *, n_low, config, **training_options):
    """Internal executor adapter; bind materialized source and recheck before handoff."""
    from dsnnml.training.modal_training import fit_modal_compensator

    if {"source_evidence", "defer_checkpoint_cleanup"}.intersection(training_options):
        raise ValueError("source evidence and checkpoint cleanup are owned by the executor")
    fixed = copy.deepcopy(artifact)
    pod, snapshots, rows, evidence = load_modal_dataset(fixed, n_low=n_low)
    model, result, fingerprint = fit_modal_compensator(pod, snapshots, n_low=n_low, config=config,
        source_evidence=evidence, defer_checkpoint_cleanup=True, **rows, **training_options)
    # Check pinned bytes again, without refitting or trusting caller-provided provenance.
    _read(_reference(fixed, "dataset", "npz"), _LIMIT)
    # The executor must clear only after all delivery artifacts are committed.
    return model, result, fingerprint
