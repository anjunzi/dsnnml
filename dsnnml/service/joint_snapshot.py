"""Strict joint inference validation, not a public candidate eligibility grant."""

import math

import torch

from dsnnml.service.gnn_snapshot import validate_gnn_pod
from dsnnml.training.joint_candidate_identity import validate_joint_training_evidence
from dsnnml.training.temporal_field_artifact import (
    JOINT_CANDIDATE_SCHEMA,
    MAX_MODEL_ELEMENTS,
    _identity,
    _restore,
)

_KEYS = {"schema", "node_id", "execution_fingerprint", "field_variables", "point_ids",
    "basis_identity", "time_step", "source_identity", "sequence_length", "n_modes", "decoder_hidden",
    "hidden_dims", "dropout", "state_dict", "history", "best_epoch", "pod_report", "training_evidence"}


def validate_joint_snapshot(payload, *, node_id, execution_fingerprint, check=lambda: None):
    """Return a new CPU model; reject missing evidence rather than invent it.

    A caller must separately pin the successful service-owned Run, original
    recipe and files. This does not read paths, fit POD, infer or train a model.
    """
    check()
    _identity(node_id, execution_fingerprint)
    if (not isinstance(payload, dict) or set(payload) != _KEYS
            or payload.get("schema") not in ("joint-temporal-final-v1", JOINT_CANDIDATE_SCHEMA)):
        raise ValueError("joint candidate snapshot requires exact keys and observed training evidence")
    hidden, sequence = payload.get("hidden_dims"), payload.get("sequence_length")
    if (not isinstance(hidden, list) or not 1 <= len(hidden) <= 4
            or any(type(size) is not int or not 1 <= size <= 256 for size in hidden)
            or type(sequence) is not int or not 1 <= sequence <= 1024
            or not isinstance(payload.get("history"), list) or not 1 <= len(payload["history"]) <= 256):
        raise ValueError("joint snapshot exceeds controlled architecture/training budget")
    validate_joint_training_evidence(payload["training_evidence"],
        source_identity=payload["source_identity"], sequence_length=sequence)
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("invalid joint snapshot tensor state")
    elements = 0
    for name, value in state.items():
        check()
        if (not isinstance(name, str) or not isinstance(value, torch.Tensor)
                or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != torch.float32):
            raise ValueError("joint snapshot requires dense CPU float32 tensors")
        elements += value.numel()
        if elements > MAX_MODEL_ELEMENTS:
            raise ValueError("joint snapshot exceeds tensor allocation budget")
    fit = _restore(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    report = fit.pod_report
    joint = report.get("joint")
    if (not isinstance(joint, dict)
            or set(joint) != {"loss", "frozen", "trainable", "optimizer", "parameter_update_l2"}
            or joint["loss"] != "train_scaled_physical_field_mse" or joint["optimizer"] != "Adam_shared"
            or joint["frozen"] != ["PODReducer"] or joint["trainable"] != ["LSTMBlackbox", "residual_decoder"]
            or not isinstance(joint["parameter_update_l2"], dict)
            or set(joint["parameter_update_l2"]) != {"network", "residual_decoder"}
            or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                   for v in joint["parameter_update_l2"].values())):
        raise ValueError("invalid joint training objective/update report")
    config = {"field_dim": fit.model.field_dim, "n_modes": fit.model.pod.config.n_modes,
              "field_variables": list(fit.field_variables)}
    validate_gnn_pod({"config": config, "state_dict": fit.model.pod.state_dict(),
        "fit_report": {key: value for key, value in report.items() if key != "joint"}}, config, check=check)
    evidence = payload["training_evidence"]
    plan = evidence["window_plans"]["train"]
    count = (evidence["frozen_parent"]["pod_fit_samples"] if payload["schema"] == JOINT_CANDIDATE_SCHEMA
             else plan["stop"] - plan["start"])
    if report["n_snapshots"] != count or fit.model.pod.config.n_modes >= count:
        raise ValueError("joint POD fit count disagrees with training partition")
    if any(not (scale >= 1e-6).all() for scale in (
        fit.model.field_scale, fit.model.network.input_std, fit.model.network.output_std,
    )):
        raise ValueError("joint snapshot scales violate the clamp policy")
    check()
    return fit
