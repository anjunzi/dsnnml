"""Internal LSTM parent preparation; public candidate admission is not enabled yet."""

import re

from dsnnml.service.lstm_snapshot import model_configuration, validate_lstm_snapshot
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def validate_lstm_parent(payload, configuration, preprocessing, expected_state, dataset_fingerprint):
    """Validate all inherited state before installation; no RNG or model mutation."""
    if configuration.get("attention_enabled") is not False or preprocessing.get("pinn_enabled") is not False:
        raise ValueError("LSTM candidates require a standalone non-PINN blackbox")
    if (not isinstance(dataset_fingerprint, dict)
            or set(dataset_fingerprint) != {"kind", "sha256"}
            or dataset_fingerprint.get("kind") != "lstm-window-tensors-v1"
            or not isinstance(dataset_fingerprint.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", dataset_fingerprint["sha256"])):
        raise ValueError("invalid candidate window dataset fingerprint")
    state = validate_lstm_snapshot(payload, configuration, preprocessing, expected_state)
    if payload["dataset_fingerprint"]["sha256"] == dataset_fingerprint["sha256"]:
        raise ValueError("LSTM candidates require changed window data")
    return state


def load_lstm_parent(workspace, spec, model, preprocessing, dataset_fingerprint):
    """Install a sibling Run's pinned weights and normalization after full checks.

    New optimizer construction remains Trainer's responsibility. This function
    neither restores progress nor modifies the parent files or payload tensors.
    """
    from dsnnml.domain.incremental import validate_incremental

    validate_incremental(spec)
    if "assessment" in spec:
        raise ValueError("LSTM candidate assessment is not enabled yet")
    root = workspace.absolute()
    parent = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    payload = read_pinned_snapshot(parent, spec, "LSTMBlackbox")
    state = validate_lstm_parent(payload, model_configuration(model), preprocessing,
                                 model.state_dict(), dataset_fingerprint)
    model.load_state_dict(state)
    return {**spec, "status": "candidate_pending_approval", "auto_publish": False,
            "parent_dataset_fingerprint": dict(payload["dataset_fingerprint"]),
            "candidate_dataset_fingerprint": dict(dataset_fingerprint),
            "normalization": "frozen_parent_training_statistics", "optimizer": "new_AdamW",
            "catastrophic_forgetting_evaluated": False}
