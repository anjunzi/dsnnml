"""Strict numerical validation of a same-grid final inference payload.

This is not parent admission: callers must pin the successful Run, recipe,
artifact digest and actual training identity separately. No files are read and
no optimizer is restored. Joint temporal models are deliberately excluded.
"""

import re

import torch

from dsnnml.service.gnn_snapshot import validate_gnn_pod
from dsnnml.training.temporal_field_artifact import MAX_MODEL_ELEMENTS, _identity, _restore

_KEYS = {
    "schema", "node_id", "execution_fingerprint", "field_variables", "point_ids",
    "basis_identity", "time_step", "source_identity", "sequence_length", "n_modes",
    "hidden_dims", "dropout", "state_dict", "history", "best_epoch", "pod_report", "training_evidence",
}


def validate_temporal_snapshot(payload, *, node_id, execution_fingerprint, check=lambda: None):
    """Return an independent CPU inference model after bounded strict validation.

    Reuse final-artifact architecture/normalization validation and the existing
    numerical POD validator (the latter does not require GNN topology). Never
    infer candidate eligibility merely from this function succeeding.
    """
    check()
    _identity(node_id, execution_fingerprint)
    if (not isinstance(payload, dict) or not _KEYS <= set(payload) or set(payload) - _KEYS - {"component_definitions"}
            or payload.get("schema") != "same-grid-temporal-final-v2"):
        raise ValueError("invalid same-grid temporal snapshot schema or keys")
    if not isinstance(payload.get("source_identity"), str) or not re.fullmatch(
        "[0-9a-f]{64}", payload["source_identity"]
    ):
        raise ValueError("temporal snapshot requires explicit source identity")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("invalid temporal snapshot tensor state")
    elements = 0
    for name, value in state.items():
        check()
        if (not isinstance(name, str) or not isinstance(value, torch.Tensor)
                or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != torch.float32):
            raise ValueError("temporal snapshot requires CPU strided float32 tensors")
        elements += value.numel()
        if elements > MAX_MODEL_ELEMENTS:
            raise ValueError("temporal snapshot exceeds tensor allocation budget")
    # _restore constructs inside fork_rng and copies tensors into a fresh model.
    fit = _restore(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    config = {"field_dim": len(fit.point_ids) * len(fit.field_variables),
              "n_modes": fit.model.pod.config.n_modes, "field_variables": list(fit.field_variables)}
    validate_gnn_pod({"config": config, "state_dict": fit.model.pod.state_dict(),
                      "fit_report": fit.pod_report}, config, check=check)
    if fit.model.pod.config.n_modes >= fit.pod_report["n_snapshots"]:
        raise ValueError("temporal POD rank exceeds centered training observations")
    train = payload["training_evidence"]["window_plans"]["train"]
    origin = payload["training_evidence"].get("frozen_parent")
    count = origin["pod_fit_samples"] if origin else train["stop"] - train["start"]
    if fit.pod_report["n_snapshots"] != count:
        raise ValueError("temporal POD report disagrees with original training partition")
    check()
    return fit
