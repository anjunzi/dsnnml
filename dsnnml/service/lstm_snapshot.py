"""Versioned LSTM inference state, separate from optimizer/progress checkpoints."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import uuid


def window_dataset_fingerprint(loaders, check=lambda: None):
    """Hash the loaded split tensors without iterating shuffled loaders or using RNG.

    This identifies actual windowed values, not Parquet file bytes or data provenance.
    Only the contiguous CPU float32 TensorDatasets used by the production reader apply.
    """
    import torch
    from torch.utils.data import TensorDataset

    digest = hashlib.sha256(b"lstm-window-tensors-v1\0")
    if len(loaders) != 3:
        raise ValueError("LSTM snapshot requires train/validation/test splits")
    for split, loader in zip(("train", "validation", "test"), loaders):
        if not isinstance(loader.dataset, TensorDataset) or len(loader.dataset.tensors) != 2:
            raise ValueError("LSTM snapshot requires paired TensorDatasets")
        inputs, targets = loader.dataset.tensors
        if (inputs.ndim != 3 or targets.ndim != 3 or inputs.shape[:2] != targets.shape[:2]
                or min(inputs.shape) < 1 or min(targets.shape) < 1):
            raise ValueError("LSTM snapshot split dimensions are invalid")
        for role, tensor in (("inputs", inputs), ("targets", targets)):
            if (tensor.device.type != "cpu" or tensor.dtype != torch.float32
                    or tensor.layout != torch.strided or not tensor.is_contiguous()):
                raise ValueError("LSTM snapshot requires contiguous CPU float32 data")
            metadata = json.dumps([split, role, list(tensor.shape)], separators=(",", ":")).encode()
            digest.update(len(metadata).to_bytes(8, "little"))
            digest.update(metadata)
            flat = tensor.view(-1)
            for offset in range(0, flat.numel(), 262144):
                check()
                chunk = flat[offset:offset + 262144]
                if not torch.isfinite(chunk).all():
                    raise ValueError("LSTM dataset contains non-finite values")
                digest.update(chunk.numpy().astype("<f4", copy=False).tobytes())
    return {"kind": "lstm-window-tensors-v1", "sha256": digest.hexdigest()}


def model_configuration(model):
    config = model.config
    result = {key: copy.deepcopy(getattr(config, key)) for key in (
        "input_dim", "output_dim", "input_variables", "output_variables", "hidden_dims",
        "attention_heads", "seq_len", "dropout",
    )}
    result["attention_enabled"] = model.attention is not None
    definition = getattr(model, "component_definition", None)
    if definition is not None:
        from dsnnml.domain.lstm_architecture import validate_lstm_definition

        pinned = validate_lstm_definition(definition)
        if (result["attention_enabled"] or result["hidden_dims"] != pinned["architecture"]["hidden_dims"]
                or result["dropout"] != pinned["architecture"]["dropout"]):
            raise ValueError("custom LSTM configuration differs from pinned definition")
        result["component_definition"] = pinned
    return result


def _same_metadata(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False


def validate_lstm_snapshot(payload, expected_configuration, expected_preprocessing, expected_state):
    """Pure validation of an already restricted-loaded CPU payload; no model mutation."""
    import torch

    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or payload.get("kind") != "inference_snapshot" or payload.get("component") != "LSTMBlackbox"):
        raise ValueError("not a versioned LSTM inference snapshot")
    identity = payload.get("dataset_fingerprint")
    if (not isinstance(identity, dict) or identity.get("kind") != "lstm-window-tensors-v1"
            or not isinstance(identity.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", identity["sha256"])):
        raise ValueError("invalid LSTM dataset fingerprint")
    if not _same_metadata(payload.get("model_config"), expected_configuration):
        raise ValueError("LSTM structure or variable order mismatch")
    if not _same_metadata(payload.get("preprocessing"), expected_preprocessing):
        raise ValueError("LSTM preprocessing mismatch")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("invalid LSTM tensor keys")
    for name, value in state.items():
        reference = expected_state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.dtype != reference.dtype
                or value.shape != reference.shape or not torch.isfinite(value).all()):
            raise ValueError("invalid LSTM tensor: " + name)
        if name in {"input_std", "output_std"} and not (value > 0).all():
            raise ValueError("invalid LSTM normalization scale: " + name)
    return state


def save_lstm_snapshot(path, model, preprocessing, dataset_fingerprint, *, check=lambda: None):
    """Atomically save portable inference tensors and the configuration they require."""
    import torch

    check()
    configuration = model_configuration(model)
    payload = {"schema_version": "1.0", "kind": "inference_snapshot", "component": "LSTMBlackbox",
               "model_config": configuration, "preprocessing": preprocessing,
               "dataset_fingerprint": dataset_fingerprint,
               "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}}
    validate_lstm_snapshot(payload, configuration, preprocessing, model.state_dict())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
