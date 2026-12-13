"""Bounded dual stateless inference, distinct from session version switching."""

import copy
import hashlib
import json
import math
import time

import numpy as np
import torch

from dsnnml.inference.engine import EngineError
from dsnnml.models.transition_layer import SmoothTransitionConfig, SmoothTransitionLayer


def validate_transition_models(engine, high, low, *, kind):
    """Validate fixed identities and declared variable alignment without executing."""
    infos = []
    models = {item.model_id: item for item in engine.list_models()}
    for ref in (high, low):
        if not isinstance(ref, dict) or set(ref) != {
                "model_id", "model_sha256", "input_names", "input_units", "output_names", "output_units"}:
            raise ValueError("transition model reference fields mismatch")
        if not isinstance(ref["model_id"], str):
            raise ValueError("transition model id must be a string")
        info = models.get(ref["model_id"])
        if info is None or info.model_sha256 != ref["model_sha256"]:
            raise EngineError("transition model identity mismatch")
        if info.kind != kind or not 1 <= info.input_dim <= 32 or not 1 <= info.output_dim <= 4096:
            raise EngineError("transition requires bounded models of the requested kind")
        for key, width in (("input_names", info.input_dim), ("input_units", info.input_dim),
                           ("output_names", info.output_dim), ("output_units", info.output_dim)):
            labels = ref[key]
            if (not isinstance(labels, list) or len(labels) != width
                    or any(not isinstance(v, str) or not v.strip() or v.strip() != v or len(v) > 128 for v in labels)
                    or (key.endswith("names") and len(set(labels)) != width)):
                raise ValueError("transition labels must match model dimensions")
        infos.append(info)
    for key in ("input_names", "input_units", "output_names", "output_units"):
        if high[key] != low[key]:
            raise ValueError("transition requires identical declared variable order and units")
    return infos


def transition_registered_models(engine, high, low, inputs, times, window, *, check_cancelled=None):
    """Execute pinned models on identical inputs and blend corresponding outputs.

    Labels are declarations, not provenance. No unit conversion, field lift or
    recurrent state migration is inferred. Native calls need outer isolation;
    this internal adapter only checks a cooperative 30-second deadline.
    """
    if getattr(engine, "device", "cpu") != "cpu":
        raise EngineError("transition adapter requires a CPU inference engine")
    fixed = copy.deepcopy(dict(high=high, low=low, inputs=inputs, times=times, window=window))
    high, low, inputs, times, window = (fixed[k] for k in ("high", "low", "inputs", "times", "window"))
    infos = validate_transition_models(engine, high, low, kind="stateless")
    if not isinstance(window, dict) or set(window) != {"t_start", "t_end", "smoothness"}:
        raise ValueError("transition window fields mismatch")
    layer = SmoothTransitionLayer(SmoothTransitionConfig(**window))
    if (not isinstance(inputs, list) or not 1 <= len(inputs) <= 2048
            or len(inputs) * infos[0].output_dim > 8192
            or not isinstance(times, list) or len(times) != len(inputs)):
        raise ValueError("transition requires bounded paired input rows and times")
    for row in inputs:
        if (not isinstance(row, list) or len(row) != infos[0].input_dim
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError("invalid transition input row")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in times):
        raise ValueError("transition times must be finite numbers")
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("transition time order must be nondecreasing")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(inputs, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("transition inputs exceed float32 range")
    time_tensor = torch.tensor(times, dtype=torch.float64)
    weights = layer.weight(time_tensor)
    deadline = time.monotonic() + 30

    def check():
        if check_cancelled is not None:
            check_cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("transition cooperative deadline exceeded")

    sides = []
    for info in infos:
        rows = []
        for row in values:
            check()
            result, _ = engine.predict(info.model_id, row.reshape(1, -1))
            check()
            if result.shape != (1, info.output_dim) or not np.isfinite(result).all():
                raise ValueError("invalid transition model output")
            rows.append(result[0].tolist())
        sides.append(torch.tensor(rows, dtype=torch.float64))
    blended = layer.blend(time_tensor, *sides)
    if not torch.isfinite(blended).all():
        raise ValueError("nonfinite transition output")
    check()

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
            allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()

    report = dict(contract="registered-onnx-transition-v1", high=high, low=low, window=window,
        times=times, high_weights=weights.tolist(), high_outputs=sides[0].tolist(),
        low_outputs=sides[1].tolist(), outputs=blended.tolist(), input_request_sha256=digest(fixed),
        model_execution_verified=True, physical_semantics_verified=False, session_mutated=False,
        execution=dict(device="cpu", inference_batch_size=1, cooperative_timeout_seconds=30))
    report["report_sha256"] = digest(report)
    return report
