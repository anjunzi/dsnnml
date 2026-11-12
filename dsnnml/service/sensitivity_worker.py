"""Bounded child process for pinned ONNX sensitivity; no public path input."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dsnnml.analysis.sensitivity_report import plan_sensitivity
from dsnnml.inference.registry import MAX_MODEL_BYTES
from dsnnml.service.pod_projection_worker import _SLOT, MAX_JSON_BYTES

TIMEOUT_SECONDS = 30


class SensitivityBusyError(RuntimeError):
    """The shared bounded CPU slot is occupied."""


def verify_report(report, digest, request, selection):
    plan = plan_sensitivity(request)
    model = report.get("model", {})
    metrics = report.get("metrics", {})
    expected = {"first_order", "total_order"} if plan["method"] == "sobol" else {"mu_star", "sigma"}
    if (report.get("schema_version") != "1.0" or report.get("plan") != plan
            or model.get("model_sha256") != digest or model.get("model_id") != "sensitivity-source"
            or model.get("input_dim") != len(plan["bounds"])
            or type(model.get("output_dim")) is not int or not 1 <= model["output_dim"] <= 4096
            or report.get("evaluated_rows") != plan["evaluation_rows"]
            or report.get("input_units") != selection["input_units"]
            or report.get("output_selection") != {"index": selection["output_index"],
                "name": selection["output_name"], "unit": selection["output_unit"]}
            or set(metrics) != expected):
        raise ValueError("sensitivity child report identity mismatch")
    for values in metrics.values():
        if (not isinstance(values, list) or len(values) != len(plan["bounds"])
                or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values)):
            raise ValueError("sensitivity child report metrics invalid")
    ranking_metric = metrics["total_order" if plan["method"] == "sobol" else "mu_star"]
    ranking = sorted(range(len(ranking_metric)), key=lambda i: -ranking_metric[i])
    if report.get("ranking") != [plan["input_names"][i] for i in ranking]:
        raise ValueError("sensitivity child ranking mismatch")
    return report


def analyze_isolated(raw_model, expected_sha256, request, selection, *, check_cancelled=None):
    """Use pinned bytes from a trusted caller; terminate child on cancel/timeout.

    Shared per-process slot and wall timeout are not an OS memory sandbox.
    """
    plan_sensitivity(request)
    if (type(raw_model) is not bytes or not 0 < len(raw_model) <= MAX_MODEL_BYTES
            or hashlib.sha256(raw_model).hexdigest() != expected_sha256):
        raise ValueError("sensitivity model bytes do not match expected digest")
    if set(selection) != {"output_index", "input_units", "output_name", "output_unit"}:
        raise ValueError("sensitivity output selection fields invalid")
    encoded = json.dumps({"digest": expected_sha256, "request": request, "selection": selection},
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("sensitivity request too large")
    if check_cancelled is not None:
        check_cancelled()
    if not _SLOT.acquire(blocking=False):
        raise SensitivityBusyError("sensitivity CPU slot busy")
    try:
        with tempfile.TemporaryDirectory(prefix="dsnnml-sensitivity-") as directory:
            root = Path(directory)
            (root / "model.onnx").write_bytes(raw_model)
            (root / "request.json").write_bytes(encoded)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
            command = [sys.executable, "-c", "import onnx; from dsnnml.service.sensitivity_worker import main; main()", directory]
            deadline = time.monotonic() + TIMEOUT_SECONDS
            child = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while child.poll() is None:
                    if check_cancelled is not None:
                        check_cancelled()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("sensitivity isolated wall timeout")
                    try:
                        child.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise ValueError("sensitivity isolated worker failed")
                if check_cancelled is not None:
                    check_cancelled()
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            with (root / "report.json").open("rb") as stream:
                raw = stream.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise ValueError("sensitivity report too large")
            return verify_report(json.loads(raw), expected_sha256, request, selection)
    finally:
        _SLOT.release()


def main():
    from dsnnml.inference import InferenceEngine
    from dsnnml.inference.sensitivity import analyze_registered_model

    root = Path(sys.argv[1])
    with (root / "request.json").open("rb") as stream:
        encoded = stream.read(MAX_JSON_BYTES + 1)
    with (root / "model.onnx").open("rb") as stream:
        raw = stream.read(MAX_MODEL_BYTES + 1)
    if len(encoded) > MAX_JSON_BYTES or not 0 < len(raw) <= MAX_MODEL_BYTES:
        raise ValueError("worker input budget")
    body = json.loads(encoded)
    if hashlib.sha256(raw).hexdigest() != body["digest"]:
        raise ValueError("worker model digest mismatch")
    engine = InferenceEngine()
    engine._register_snapshot("sensitivity-source", raw)
    report = analyze_registered_model(engine, "sensitivity-source", body["digest"], body["request"], **body["selection"])
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("worker report budget")
    (root / "report.json").write_bytes(encoded)
