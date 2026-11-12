"""Fixed-byte benchmark CPU worker with bounded transport and cancellation."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dsnnml.eval.benchmark_report import METRICS
from dsnnml.inference.registry import MAX_MODEL_BYTES
from dsnnml.service.pod_projection_worker import _SLOT, MAX_JSON_BYTES
from dsnnml.service.sensitivity_source import _digest

TIMEOUT_SECONDS = 30


def verify_report(report, digest, cases):
    model = report["model"]
    if (report["contract"] != "registered-onnx-benchmark-v1" or model["model_sha256"] != digest
            or model["model_id"] != "benchmark-source" or report["input_request_sha256"] != _digest(cases)
            or report["model_execution_verified"] is not True or report["dataset_binding_verified"] is not False
            or report["training_performed"] is not False
            or report["report_sha256"] != _digest({k: v for k, v in report.items() if k != "report_sha256"})
            or type(model["input_dim"]) is not int or not 1 <= model["input_dim"] <= 32
            or type(model["output_dim"]) is not int or not 1 <= model["output_dim"] <= 4096):
        raise ValueError("benchmark report identity mismatch")
    identities = [{k: c[k] for k in ("name", "output_name", "output_unit", "pass_rule", "min_pass")} for c in cases]
    for item, case in zip(identities, cases):
        item["sample_count"] = len(case["targets"])
    selections = [{k: c[k] for k in ("name", "output_index", "input_names", "input_units")} for c in cases]
    if (report["cases"] != identities or report["selections"] != selections
            or report["submitted_samples"] != sum(len(c["targets"]) for c in cases)
            or len(report["report"]["cases"]) != len(cases)
            or report["execution"] != {"device": "cpu", "inference_batch_size": 1, "cooperative_timeout_seconds": 30}):
        raise ValueError("benchmark report selection mismatch")
    passed_cases = []
    for result, case in zip(report["report"]["cases"], cases):
        if (result["name"] != case["name"] or len(result["metric_results"]) != len(case["metrics"])
                or len(case["input_names"]) != model["input_dim"] or not 0 <= case["output_index"] < model["output_dim"]):
            raise ValueError("benchmark report case mismatch")
        outcomes = []
        for metric, requested in zip(result["metric_results"], case["metrics"]):
            direction = METRICS[requested["name"]][1]
            value = metric["value"]
            if (metric["name"] != requested["name"] or metric["threshold"] != requested["threshold"]
                    or metric["direction"] != direction or type(value) not in (int, float) or not math.isfinite(value)
                    or requested["name"] in {"f1", "auc"} and not 0 <= value <= 1
                    or requested["name"] in {"rmse", "mape", "max_rel_error"} and value < 0
                    or requested["name"] == "r2" and value > 1):
                raise ValueError("benchmark report metric mismatch")
            passed = value >= requested["threshold"] if direction == "ge" else value <= requested["threshold"]
            if metric["passed"] is not passed:
                raise ValueError("benchmark report metric verdict mismatch")
            outcomes.append(passed)
        passed = (all(outcomes) if case["pass_rule"] == "all" else any(outcomes)
                  if case["pass_rule"] == "any" else sum(outcomes) >= case["min_pass"])
        if result["passed"] is not passed:
            raise ValueError("benchmark report case verdict mismatch")
        passed_cases.append(passed)
    if report["report"]["all_passed"] is not all(passed_cases):
        raise ValueError("benchmark report overall verdict mismatch")
    return report


def benchmark_isolated(raw_model, digest, cases, *, check_cancelled=None):
    if type(raw_model) is not bytes or not 0 < len(raw_model) <= MAX_MODEL_BYTES or hashlib.sha256(raw_model).hexdigest() != digest:
        raise ValueError("benchmark fixed model digest/size mismatch")
    encoded = json.dumps({"digest": digest, "cases": cases}, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("benchmark request size budget exceeded")
    if check_cancelled is not None:
        check_cancelled()
    if not _SLOT.acquire(blocking=False):
        raise RuntimeError("controlled CPU slot busy")
    try:
        with tempfile.TemporaryDirectory(prefix="dsnnml-benchmark-") as directory:
            root = Path(directory)
            (root / "model.onnx").write_bytes(raw_model)
            (root / "request.json").write_bytes(encoded)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
            command = [sys.executable, "-c", "import onnx; from dsnnml.service.benchmark_worker import main; main()", directory]
            deadline = time.monotonic() + TIMEOUT_SECONDS
            child = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while child.poll() is None:
                    if check_cancelled is not None:
                        check_cancelled()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("benchmark isolated deadline exceeded")
                    try:
                        child.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise ValueError("benchmark isolated evaluation failed")
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            if check_cancelled is not None:
                check_cancelled()
            with (root / "report.json").open("rb") as stream:
                raw = stream.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise ValueError("benchmark report size budget exceeded")
            report = verify_report(json.loads(raw), digest, cases)
            if check_cancelled is not None:
                check_cancelled()
            return report
    finally:
        _SLOT.release()


def main():
    from dsnnml.inference import InferenceEngine
    from dsnnml.inference.benchmark import benchmark_registered_model

    root = Path(sys.argv[1])
    with (root / "request.json").open("rb") as stream:
        encoded = stream.read(MAX_JSON_BYTES + 1)
    with (root / "model.onnx").open("rb") as stream:
        raw = stream.read(MAX_MODEL_BYTES + 1)
    if len(encoded) > MAX_JSON_BYTES or not 0 < len(raw) <= MAX_MODEL_BYTES:
        raise ValueError("benchmark worker input budget")
    body = json.loads(encoded)
    if hashlib.sha256(raw).hexdigest() != body["digest"]:
        raise ValueError("benchmark worker digest mismatch")
    engine = InferenceEngine()
    engine._register_snapshot("benchmark-source", raw)
    report = benchmark_registered_model(engine, "benchmark-source", body["digest"], body["cases"])
    report["report_sha256"] = _digest(report)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("benchmark worker report budget")
    (root / "report.json").write_bytes(encoded)
