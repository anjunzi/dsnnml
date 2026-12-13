"""Benchmark actual registered vector ONNX outputs; no service ownership claim."""

import copy
import hashlib
import json
import math
import time

import numpy as np

from dsnnml.eval.benchmark_report import evaluate_benchmark
from dsnnml.inference.engine import EngineError


def benchmark_registered_model(engine, model_id, model_sha256, cases, *, timeout_seconds=30, check_cancelled=None):
    """Internal single-row CPU adapter. Native calls need outer process isolation."""
    if getattr(engine, "device", "cpu") != "cpu":
        raise EngineError("benchmark adapter requires a CPU inference engine")
    info = next((item for item in engine.list_models() if item.model_id == model_id), None)
    if info is None or info.model_sha256 != model_sha256:
        raise EngineError("benchmark model identity mismatch")
    if info.kind != "stateless" or not 1 <= info.input_dim <= 32 or not 1 <= info.output_dim <= 4096:
        raise EngineError("benchmark requires bounded stateless vector model")
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 60):
        raise ValueError("invalid benchmark cooperative timeout")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 16:
        raise ValueError("requires 1..16 benchmark cases")
    fixed = copy.deepcopy(cases)
    prepared, arrays = [], []
    for case in fixed:
        expected = {"name", "inputs", "targets", "metrics", "pass_rule", "min_pass", "output_name",
                    "output_unit", "output_index", "input_names", "input_units"}
        if not isinstance(case, dict) or set(case) != expected:
            raise ValueError("benchmark inference case fields mismatch")
        index = case["output_index"]
        if type(index) is not int or not 0 <= index < info.output_dim:
            raise ValueError("invalid benchmark output index")
        for key in ("input_names", "input_units"):
            labels = case[key]
            if (not isinstance(labels, list) or len(labels) != info.input_dim
                    or any(not isinstance(s, str) or not s.strip() or s != s.strip() or len(s) > 128 for s in labels)):
                raise ValueError("input labels must match model width")
        if len(set(case["input_names"])) != info.input_dim:
            raise ValueError("duplicate input names")
        rows = case["inputs"]
        if (not isinstance(rows, list) or not 1 <= len(rows) <= 2048
                or not isinstance(case["targets"], list) or len(rows) != len(case["targets"])):
            raise ValueError("benchmark inputs must match bounded targets")
        for row in rows:
            if (not isinstance(row, list) or len(row) != info.input_dim
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
                raise ValueError("invalid benchmark input row")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("benchmark inputs exceed float32 range")
        arrays.append(values)
        prepared.append({key: value for key, value in case.items()
                         if key not in {"inputs", "output_index", "input_names", "input_units"}})
        # Preflight metric/rule/target/budget semantics before any native inference.
        prepared[-1]["predictions"] = list(case["targets"])
    evaluate_benchmark(prepared)
    deadline = time.monotonic() + timeout_seconds

    def check():
        if check_cancelled is not None:
            check_cancelled()
        if time.monotonic() >= deadline:
            raise TimeoutError("benchmark cooperative inference deadline exceeded")

    for case, output, values in zip(fixed, prepared, arrays):
        predictions = []
        for row in values:
            check()
            result, _ = engine.predict(model_id, row.reshape(1, -1))
            check()
            if result.shape != (1, info.output_dim) or not np.isfinite(result).all():
                raise ValueError("invalid benchmark model output")
            predictions.append(float(result[0, case["output_index"]]))
        output["predictions"] = predictions
    check()
    report = evaluate_benchmark(prepared)
    report["limitations"][0] = "预测来自固定摘要的已登记ONNX实际执行；真值/单位为调用方声明，未认证数据来源或生产Run。"
    report["model_execution_verified"] = True
    report["contract"] = "registered-onnx-benchmark-v1"
    report["model"] = {"model_id": info.model_id, "model_sha256": info.model_sha256,
                       "input_dim": info.input_dim, "output_dim": info.output_dim}
    report["input_request_sha256"] = hashlib.sha256(json.dumps(fixed, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    report["selections"] = [{"name": c["name"], "output_index": c["output_index"],
        "input_names": c["input_names"], "input_units": c["input_units"]} for c in fixed]
    report["execution"] = {"device": "cpu", "inference_batch_size": 1,
                           "cooperative_timeout_seconds": timeout_seconds}
    check()
    return report
