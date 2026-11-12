"""Fixed dual-model bytes, bounded CPU child and verified blend evidence."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from dsnnml.inference.registry import MAX_MODEL_BYTES
from dsnnml.models.transition_layer import SmoothTransitionConfig, SmoothTransitionLayer
from dsnnml.service.pod_projection_worker import _SLOT, MAX_JSON_BYTES
from dsnnml.service.sensitivity_source import _digest

TIMEOUT_SECONDS = 30


def verify_report(report, body):
    if (report["contract"] != "registered-onnx-transition-v1"
            or report["input_request_sha256"] != _digest(body)
            or report["report_sha256"] != _digest({k: v for k, v in report.items() if k != "report_sha256"})
            or report["model_execution_verified"] is not True
            or report["physical_semantics_verified"] is not False or report["session_mutated"] is not False
            or report["execution"] != dict(device="cpu", inference_batch_size=1, cooperative_timeout_seconds=30)):
        raise ValueError("transition report identity mismatch")
    for key in ("high", "low", "window", "times"):
        if _digest(report[key]) != _digest(body[key]):
            raise ValueError("transition report request mismatch")
    rows, width = len(body["times"]), len(body["high"]["output_names"])
    if not 1 <= rows <= 2048 or not 1 <= width <= 4096 or rows * width > 8192:
        raise ValueError("transition report shape budget")
    arrays = []
    for key in ("high_outputs", "low_outputs", "outputs"):
        values = report[key]
        if (not isinstance(values, list) or len(values) != rows
                or any(not isinstance(row, list) or len(row) != width
                       or any(type(v) not in (int, float) for v in row) for row in values)):
            raise ValueError("transition report output shape/type")
        array = np.asarray(values, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("transition report nonfinite output")
        arrays.append(torch.from_numpy(array))
    layer = SmoothTransitionLayer(SmoothTransitionConfig(**body["window"]))
    times = torch.tensor(body["times"], dtype=torch.float64)
    if (report["high_weights"] != layer.weight(times).tolist()
            or not torch.equal(arrays[2], layer.blend(times, arrays[0], arrays[1]))):
        raise ValueError("transition report blend mismatch")
    return report


def transition_isolated(high_bytes, low_bytes, body, *, check_cancelled=None):
    if not isinstance(body, dict) or set(body) != {"high", "low", "inputs", "times", "window"}:
        raise ValueError("transition request fields mismatch")
    for raw, key in ((high_bytes, "high"), (low_bytes, "low")):
        if (type(raw) is not bytes or not 0 < len(raw) <= MAX_MODEL_BYTES
                or hashlib.sha256(raw).hexdigest() != body[key]["model_sha256"]):
            raise ValueError("transition fixed model digest/size mismatch")
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("transition request size budget exceeded")
    fixed = json.loads(encoded)
    if check_cancelled is not None:
        check_cancelled()
    if not _SLOT.acquire(blocking=False):
        raise RuntimeError("controlled CPU slot busy")
    try:
        with tempfile.TemporaryDirectory(prefix="dsnnml-transition-") as directory:
            root = Path(directory)
            (root / "high.onnx").write_bytes(high_bytes)
            (root / "low.onnx").write_bytes(low_bytes)
            (root / "request.json").write_bytes(encoded)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
            command = [sys.executable, "-c", "import onnx; from dsnnml.service.transition_worker import main; main()", directory]
            deadline = time.monotonic() + TIMEOUT_SECONDS
            child = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while child.poll() is None:
                    if check_cancelled is not None:
                        check_cancelled()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("transition isolated deadline exceeded")
                    try:
                        child.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise ValueError("transition isolated evaluation failed")
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            if check_cancelled is not None:
                check_cancelled()
            with (root / "report.json").open("rb") as stream:
                raw = stream.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise ValueError("transition report size budget exceeded")
            report = verify_report(json.loads(raw), fixed)
            if check_cancelled is not None:
                check_cancelled()
            return report
    finally:
        _SLOT.release()


def main():
    from dsnnml.inference import InferenceEngine
    from dsnnml.inference.transition import transition_registered_models

    root = Path(sys.argv[1])
    with (root / "request.json").open("rb") as stream:
        encoded = stream.read(MAX_JSON_BYTES + 1)
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("transition child request budget")
    body = json.loads(encoded)
    engine = InferenceEngine()
    registered = {}
    for key in ("high", "low"):
        with (root / (key + ".onnx")).open("rb") as stream:
            raw = stream.read(MAX_MODEL_BYTES + 1)
        if not 0 < len(raw) <= MAX_MODEL_BYTES or hashlib.sha256(raw).hexdigest() != body[key]["model_sha256"]:
            raise ValueError("transition child model budget/digest")
        name = body[key]["model_id"]
        if name in registered:
            if registered[name] != raw:
                raise ValueError("conflicting model identity")
        else:
            engine._register_snapshot(name, raw)
            registered[name] = raw
    report = transition_registered_models(engine, **body)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("transition child report budget")
    (root / "report.json").write_bytes(encoded)
