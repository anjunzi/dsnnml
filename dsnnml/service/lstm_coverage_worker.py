"""Bounded numerical LSTM coverage process over service-pinned bytes."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dsnnml.analysis.temporal_coverage import plan_window_rows
from dsnnml.service.pod_projection_worker import _SLOT, MAX_JSON_BYTES
from dsnnml.service.sensitivity_source import _digest

TIMEOUT_SECONDS = 30
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_DATA_BYTES = 8 * 1024 * 1024


def verify_report(body, report):
    if (report.get("contract") != "lstm-coverage-numerical-v1"
            or any(report.get(k) != body[k] for k in ("snapshot_sha256", "dataset_sha256", "columns"))
            or report.get("run_authority_verified") is not False or report.get("request_sha256") != _digest(body)
            or report.get("report_sha256") != _digest({k: v for k, v in report.items() if k != "report_sha256"})):
        raise ValueError("LSTM coverage child report identity mismatch")
    result, counts = report["result"], report["split_window_counts"]
    selection, coverage = result["selection"], result["coverage"]
    expected_selection = plan_window_rows(selection["source_row_count"], seq_len=selection["seq_len"],
        stride=selection["stride"], ratios=selection["ratios"], split=body["split"])
    if selection != expected_selection:
        raise ValueError("LSTM coverage child row intervals mismatch")
    if (selection["split"] != body["split"] or result["training_performed"] is not False
            or result["run_binding_verified"] is not False or len(counts) != 3
            or any(type(n) is not int or n < 1 for n in counts)
            or counts[("train", "validation", "test").index(body["split"])] != selection["window_count"]
            or not 1 <= selection["selected_row_count"] <= 4096
            or coverage["submitted_rows"] != selection["selected_row_count"]
            or coverage["input_names"] != body["parameters"]["input_names"]
            or coverage["input_units"] != body["parameters"]["input_units"]
            or coverage["bounds"] != body["parameters"]["bounds"]):
        raise ValueError("LSTM coverage child selection mismatch")
    for field in ("marginal_coverage", "pairwise_coverage", "boundary_coverage"):
        value = coverage["report"][field]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid LSTM coverage metric")
    identity = report["window_fingerprint"]
    if identity.get("kind") != "lstm-window-tensors-v1" or not re.fullmatch(r"[0-9a-f]{64}", identity.get("sha256", "")):
        raise ValueError("invalid LSTM window fingerprint")
    return report


def inspect_isolated(snapshot, data, body, *, check_cancelled=None):
    """Inspect fixed bytes; cancellation raises only after child cleanup."""
    if check_cancelled is not None:
        check_cancelled()
    for raw, name, limit in ((snapshot, "snapshot", MAX_SNAPSHOT_BYTES), (data, "dataset", MAX_DATA_BYTES)):
        if (type(raw) is not bytes or not 0 < len(raw) <= limit
                or hashlib.sha256(raw).hexdigest() != body[name + "_sha256"]):
            raise ValueError("fixed LSTM coverage input digest/size mismatch")
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("LSTM coverage request budget exceeded")
    if not _SLOT.acquire(blocking=False):
        raise RuntimeError("controlled CPU slot busy")
    try:
        with tempfile.TemporaryDirectory(prefix="dsnnml-lstm-coverage-") as directory:
            root = Path(directory)
            (root / "snapshot.pt").write_bytes(snapshot)
            (root / "data.parquet").write_bytes(data)
            (root / "request.json").write_bytes(encoded)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
            command = [sys.executable, "-c", "import onnx; from dsnnml.service.lstm_coverage_worker import main; main()", directory]
            if check_cancelled is not None:
                check_cancelled()
            deadline = time.monotonic() + TIMEOUT_SECONDS
            child = subprocess.Popen(command, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                while child.poll() is None:
                    if check_cancelled is not None:
                        check_cancelled()
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, TIMEOUT_SECONDS)
                    try:
                        child.wait(timeout=.1)
                    except subprocess.TimeoutExpired:
                        pass
                if check_cancelled is not None:
                    check_cancelled()
                if child.returncode:
                    raise ValueError("LSTM coverage numerical checks failed")
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            with (root / "report.json").open("rb") as stream:
                raw = stream.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise ValueError("LSTM coverage output budget exceeded")
            report = json.loads(raw)
            verified = verify_report(body, report)
            if check_cancelled is not None:
                check_cancelled()
            return verified
    finally:
        _SLOT.release()


def main():
    import torch

    from dsnnml.service.lstm_coverage_numerical import inspect_windows

    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    values = {}
    for name, filename, limit in (("request", "request.json", MAX_JSON_BYTES),
                                  ("snapshot", "snapshot.pt", MAX_SNAPSHOT_BYTES),
                                  ("dataset", "data.parquet", MAX_DATA_BYTES)):
        with (root / filename).open("rb") as stream:
            values[name] = stream.read(limit + 1)
        if not 0 < len(values[name]) <= limit:
            raise ValueError("LSTM coverage worker input size")
    body = json.loads(values["request"])
    if hashlib.sha256(values["dataset"]).hexdigest() != body["dataset_sha256"]:
        raise ValueError("LSTM coverage data digest mismatch")
    report = inspect_windows(body, values["snapshot"], root / "data.parquet", root)
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("LSTM coverage worker output size")
    (root / "report.json").write_bytes(encoded)
