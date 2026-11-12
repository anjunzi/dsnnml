"""Identity-bound modal inference snapshot; not an optimizer resume payload."""

import copy
import json
import os
import uuid

import torch

from dsnnml.training.modal_training import ModalTrainingModel


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def validate_modal_snapshot(payload, model, fingerprint):
    """Validate restricted-loaded CPU payload against independently owned context."""
    if type(model) is not ModalTrainingModel:
        raise ValueError("requires modal training model")
    config = dict(n_low=model.n_low, n_high=model.n_high, hidden=model.net[0].out_features)
    if (not isinstance(payload, dict) or set(payload) != {"schema_version", "kind", "component",
            "resume_supported", "config", "training_fingerprint", "state_dict"}
            or payload["schema_version"] != "1.0" or payload["kind"] != "inference_snapshot"
            or payload["component"] != "ModalTruncationCompensator" or payload["resume_supported"] is not False
            or not _same(payload["config"], config) or not _same(payload["training_fingerprint"], fingerprint)):
        raise ValueError("modal snapshot identity mismatch")
    if (not isinstance(fingerprint, dict) or fingerprint.get("contract") != "modal-training-v1"
            or fingerprint.get("hidden") != config["hidden"]
            or fingerprint.get("loss") != "raw-coefficient-mse"):
        raise ValueError("invalid modal training fingerprint")
    supervision = fingerprint.get("data", {}).get("supervision", {})
    if supervision.get("n_low") != config["n_low"] or supervision.get("n_high") != config["n_high"]:
        raise ValueError("modal fingerprint dimensions mismatch")
    state, expected = payload["state_dict"], model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("modal snapshot tensor keys mismatch")
    for name, value in state.items():
        reference = expected[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != torch.float32 or value.shape != reference.shape or not torch.isfinite(value).all()):
            raise ValueError("invalid modal snapshot tensor: " + name)
    if not torch.equal(state["output_mean"], torch.zeros_like(state["output_mean"])) or not torch.equal(
            state["output_std"], torch.ones_like(state["output_std"])):
        raise ValueError("modal snapshot must preserve identity output statistics")
    return state


def save_modal_snapshot(path, model, fingerprint, *, check=lambda: None):
    check()
    payload = dict(schema_version="1.0", kind="inference_snapshot", component="ModalTruncationCompensator",
                   resume_supported=False, config=dict(n_low=model.n_low, n_high=model.n_high,
                   hidden=model.net[0].out_features), training_fingerprint=copy.deepcopy(fingerprint),
                   state_dict={key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
    validate_modal_snapshot(payload, model, fingerprint)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
