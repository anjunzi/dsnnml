"""Portable, strictly validated anomaly inference snapshots (not epoch state)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import uuid

from dsnnml._paths import io_path


def anomaly_dataset_fingerprint(data, *, check=lambda: None):
    """Hash canonical loaded arrays, separately identifying training-only values.

    The caller supplies a validated AnomalyDataset. Chunking supports memory maps;
    no model, normalization, random sampler or file compression affects identity.
    This is content identity, not evidence of source independence or normality.
    """
    import numpy as np

    digest = hashlib.sha256(b"anomaly-window-arrays-v1\0")
    training_sha256 = None
    for name in ("train_windows", "calibration_windows", "test_windows", "test_labels"):
        values = getattr(data, name)
        labels = name == "test_labels"
        expected_dtype = np.dtype("int64" if labels else "float32")
        if (not isinstance(values, np.ndarray) or values.dtype != expected_dtype
                or values.ndim != (1 if labels else 3) or min(values.shape) < 1):
            raise ValueError("invalid canonical anomaly array: " + name)
        if not labels and values.shape[1:] != (data.seq_len, data.n_sensors):
            raise ValueError("anomaly array dimensions do not match window contract")
        if labels and len(values) != len(data.test_windows):
            raise ValueError("anomaly labels do not match test windows")
        metadata = json.dumps([name, list(values.shape)], separators=(",", ":")).encode()
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        width = math.prod(values.shape[1:])
        rows = max(1, 262144 // max(1, width))
        for start in range(0, len(values), rows):
            check()
            block = values[start:start + rows]
            if not np.isfinite(block).all() or (labels and not np.isin(block, [0, 1]).all()):
                raise ValueError("invalid anomaly array values: " + name)
            digest.update(block.astype("<i8" if labels else "<f4", copy=False).tobytes(order="C"))
        if name == "train_windows":
            training_sha256 = digest.hexdigest()
    return {"kind": "anomaly-window-arrays-v1", "sha256": digest.hexdigest(),
            "training_sha256": training_sha256}


def _same(left, right):
    try:
        return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return False


def validate_anomaly_snapshot(payload, expected_config, sensor_variables, expected_state):
    """Validate a restricted-loaded CPU payload without changing model or RNG.

    Expected state may be on the meta device; only shape/dtype are needed. Schema
    2.0 intentionally rejects earlier inference snapshots lacking data identity.
    """
    import torch

    if (not isinstance(payload, dict) or payload.get("schema_version") != "2.0"
            or payload.get("component") != "TransformerAnomalyDetector"
            or payload.get("kind") != "inference_snapshot" or payload.get("resume_supported") is not False):
        raise ValueError("not a versioned anomaly inference snapshot")
    if not _same(payload.get("config"), expected_config):
        raise ValueError("anomaly structure mismatch")
    if (not isinstance(sensor_variables, list) or not sensor_variables
            or any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in sensor_variables)
            or len(set(sensor_variables)) != len(sensor_variables)
            or len(sensor_variables) != expected_config["n_sensors"]
            or not _same(payload.get("sensor_variables"), sensor_variables)):
        raise ValueError("anomaly sensor identity or order mismatch")
    identity = payload.get("dataset_fingerprint")
    if (not isinstance(identity, dict) or set(identity) != {"kind", "sha256", "training_sha256"}
            or identity.get("kind") != "anomaly-window-arrays-v1"
            or any(not isinstance(identity.get(key), str) or not re.fullmatch("[0-9a-f]{64}", identity[key])
                   for key in ("sha256", "training_sha256"))):
        raise ValueError("invalid anomaly dataset fingerprint")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or set(state) != set(expected_state):
        raise ValueError("invalid anomaly tensor keys")
    for name, value in state.items():
        reference = expected_state[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.dtype != reference.dtype
                or value.shape != reference.shape or not torch.isfinite(value).all()):
            raise ValueError("invalid anomaly tensor: " + name)
    # Fixed positional encoding is not learned state. Check its actual formula,
    # including for meta-device preflight, without allocating another model.
    fixed = state["pos_enc.sinusoidal"]
    width = expected_config["d_model"]
    frequencies = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
    rows = max(1, 262144 // width)
    for start in range(0, expected_config["max_len"], rows):
        positions = torch.arange(start, min(start + rows, expected_config["max_len"])).unsqueeze(1).float()
        actual = fixed[start:start + rows]
        if (not torch.equal(actual[:, 0::2], torch.sin(positions * frequencies))
                or not torch.equal(actual[:, 1::2], torch.cos(positions * frequencies[:width // 2]))):
            raise ValueError("invalid fixed anomaly positional encoding")
    for name in ("normalization_mean", "normalization_scale"):
        value = payload.get(name)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.layout != torch.strided or value.dtype != torch.float32
                or value.shape != (len(sensor_variables),) or not torch.isfinite(value).all()
                or (name == "normalization_scale" and not (value > 0).all())):
            raise ValueError("invalid anomaly " + name)
    threshold = payload.get("threshold")
    if type(threshold) is not float or not math.isfinite(threshold) or not 0 <= threshold <= torch.finfo(torch.float32).max:
        raise ValueError("invalid anomaly threshold")
    calibration = payload.get("calibration")
    if (not isinstance(calibration, dict)
            or set(calibration) != {"source", "quantile", "quantile_method", "comparison", "score"}
            or calibration.get("source") != "calibration_windows_only"
            or calibration.get("quantile_method") != "linear"
            or calibration.get("comparison") != "score > threshold"
            or calibration.get("score") != "standardized_whole_window_mse"
            or type(calibration.get("quantile")) is not float or not 0 < calibration["quantile"] < 1):
        raise ValueError("invalid anomaly calibration policy")
    return state


def save_anomaly_snapshot(path, model, sensor_variables, mean, scale, threshold, quantile,
                          dataset_fingerprint, *, check=lambda: None):
    """Atomically save CPU inference state; never preserve optimizer or progress."""
    import torch

    check()
    config = copy.deepcopy(vars(model.config))
    payload = {"schema_version": "2.0", "component": "TransformerAnomalyDetector",
               "kind": "inference_snapshot", "resume_supported": False,
               "config": config, "sensor_variables": copy.deepcopy(sensor_variables),
               "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
               "normalization_mean": mean.detach().cpu().clone(),
               "normalization_scale": scale.detach().cpu().clone(), "threshold": threshold,
               "calibration": {"source": "calibration_windows_only", "quantile": quantile,
                               "quantile_method": "linear", "comparison": "score > threshold",
                               "score": "standardized_whole_window_mse"},
               "dataset_fingerprint": copy.deepcopy(dataset_fingerprint)}
    validate_anomaly_snapshot(payload, config, sensor_variables, model.state_dict())
    io_path(path.parent).mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # Use Python's extended-path handle: torch's native filename writer can
        # reject a long temporary even when the final snapshot path is shorter.
        with io_path(temporary).open("wb") as stream:
            torch.save(payload, stream)
        check()
        os.replace(io_path(temporary), io_path(path))
    finally:
        io_path(temporary).unlink(missing_ok=True)
    return path
