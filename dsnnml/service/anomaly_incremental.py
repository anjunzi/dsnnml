"""Internal parent preparation for fixed-structure anomaly candidates.

Public candidate admission/training is deliberately separate and not enabled by
this module. Parent weights do not imply permission to reuse training progress.
"""

import re

from dsnnml.service.anomaly_snapshot import validate_anomaly_snapshot
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def validate_anomaly_parent(payload, configuration, sensors, expected_state, dataset_fingerprint, quantile):
    """Pure compatibility gate, usable with meta state in a timed preflight."""
    if (not isinstance(dataset_fingerprint, dict)
            or set(dataset_fingerprint) != {"kind", "sha256", "training_sha256"}
            or dataset_fingerprint.get("kind") != "anomaly-window-arrays-v1"
            or any(not isinstance(dataset_fingerprint.get(key), str)
                   or not re.fullmatch("[0-9a-f]{64}", dataset_fingerprint[key])
                   for key in ("sha256", "training_sha256"))):
        raise ValueError("invalid anomaly candidate dataset fingerprint")
    state = validate_anomaly_snapshot(payload, configuration, sensors, expected_state)
    if type(quantile) is not float or quantile != payload["calibration"]["quantile"]:
        raise ValueError("anomaly candidates must preserve the calibration quantile")
    if payload["dataset_fingerprint"]["training_sha256"] == dataset_fingerprint["training_sha256"]:
        raise ValueError("anomaly candidates require changed training windows, not just calibration or test")
    return state


def load_anomaly_parent(workspace, spec, model, sensors, dataset_fingerprint, quantile):
    """Install pinned weights only after validation, returning frozen moments and lineage.

    The caller must create a new Adam optimizer and recalibrate on separate normal
    calibration windows. This does not restore optimizer, RNG, epoch or threshold
    as a candidate decision rule. Parent files and tensors remain unmodified.
    """
    from dsnnml.domain.incremental import validate_incremental

    validate_incremental(spec, component="TransformerAnomalyDetector")
    root = workspace.absolute()
    parent = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    payload = read_pinned_snapshot(parent, spec, "TransformerAnomalyDetector")
    state = validate_anomaly_parent(payload, vars(model.config), sensors, model.state_dict(), dataset_fingerprint, quantile)
    # Copy auxiliary state before touching the model: preparation failures must
    # not leave a partially installed model or alias the decoded parent payload.
    mean = payload["normalization_mean"].clone()
    scale = payload["normalization_scale"].clone()
    lineage = {**spec, "status": "candidate_pending_approval", "auto_publish": False,
               "normalization": "frozen_parent_training_statistics", "optimizer": "new_Adam",
               "threshold_policy": "recalibrate_normal_windows_same_quantile",
               "parent_threshold": payload["threshold"], "threshold_quantile": quantile,
               "parent_dataset_fingerprint": dict(payload["dataset_fingerprint"]),
               "candidate_dataset_fingerprint": dict(dataset_fingerprint),
               "catastrophic_forgetting_evaluated": False}
    model.load_state_dict(state)
    return mean, scale, lineage
