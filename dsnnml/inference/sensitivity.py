"""Sensitivity over an already registered immutable vector ONNX model."""

import math
import time

import numpy as np
import torch

from dsnnml.analysis.sensitivity_report import plan_sensitivity, sensitivity_report
from dsnnml.inference.engine import EngineError


def analyze_registered_model(engine, model_id, model_sha256, request, *, output_index,
                             input_units, output_name, output_unit, timeout_seconds=30,
                             check_cancelled=None):
    """Internal adapter. Units label caller-defined model I/O; no conversion.

    Single-row inference supports fixed batch=1 and limits materialized outputs.
    Deadline is cooperative, not a native inference hard timeout.
    """
    if getattr(engine, "device", "cpu") != "cpu":
        raise EngineError("sensitivity adapter requires a CPU inference engine")
    plan = plan_sensitivity(request)
    info = next((item for item in engine.list_models() if item.model_id == model_id), None)
    if info is None or info.model_sha256 != model_sha256:
        raise EngineError("sensitivity model identity does not match registered snapshot")
    if info.kind != "stateless" or info.input_dim != len(plan["bounds"]):
        raise EngineError("sensitivity requires stateless vector input matching bounds")
    if info.output_dim > 4096 or type(output_index) is not int or not 0 <= output_index < info.output_dim:
        raise ValueError("output_index or model output width exceeds sensitivity contract")
    if not isinstance(input_units, list) or len(input_units) != info.input_dim:
        raise ValueError("input_units must match input width")
    for label in input_units + [output_name, output_unit]:
        if not isinstance(label, str) or not label.strip() or len(label) > 128:
            raise ValueError("units and output name must be explicit nonempty labels")
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 60):
        raise ValueError("timeout_seconds must be finite in (0,60]")
    # Reject overflow/collapsed bounds before invoking native inference.
    with np.errstate(over="ignore", invalid="ignore"):
        bounds = np.asarray(plan["bounds"], dtype=np.float32)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("bounds must remain finite and distinct in model float32 input")
    deadline = time.monotonic() + timeout_seconds

    def check():
        if check_cancelled is not None:
            check_cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("sensitivity cooperative inference deadline exceeded")

    def predict(values):
        outputs = []
        for row in values:
            check()
            result, _ = engine.predict(model_id, row.numpy().astype(np.float32).reshape(1, -1))
            check()
            outputs.append(float(result[0, output_index]))
        return torch.tensor(outputs, dtype=torch.float64)

    result = sensitivity_report(predict, request, check_cancelled=check)
    result["model"] = {"model_id": info.model_id, "model_sha256": info.model_sha256,
                       "input_dim": info.input_dim, "output_dim": info.output_dim}
    result["output_selection"] = {"index": output_index, "name": output_name, "unit": output_unit}
    result["input_units"] = list(input_units)
    result["execution"] = {"device": "cpu", "inference_batch_size": 1,
                           "cooperative_timeout_seconds": timeout_seconds}
    result["limitations_zh"].append("输入输出名称和单位由调用方声明，未自动换算或认证；原生单次推理不能被协作时限抢占。")
    return result
