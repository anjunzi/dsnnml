# ruff: noqa: E402, I001
"""Verify the offline Transformer sample in-process or through isolated loopback HTTP."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.training.anomaly_metrics import binary_anomaly_report
from scripts._smoke_http import smoke_client as _smoke_client
from scripts.prepare_sample_data import load_verification_order

DEFAULT_REQUEST = (
    ROOT / "sample_data/minimal_transformer_anomaly/production_order.local.json"
)


def _wait_terminal(client, job_id, timeout):
    deadline = time.monotonic() + timeout
    while True:
        response = client.get(f"/jobs/{job_id}")
        response.raise_for_status()
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        if time.monotonic() >= deadline:
            client.post(f"/jobs/{job_id}/cancel", json={"reason": "smoke timeout"})
            raise TimeoutError(job_id)
        time.sleep(0.2)


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu", *,
    transport: str = "in-process",
    candidate_request: _typing.Union[Path, None] = None,
) -> dict:
    if transport not in {"in-process", "http"}:
        raise ValueError("transport must be in-process or http")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    request = load_verification_order(request_path)
    request["device"] = device
    graph = request["recipe_snapshot"]
    node = graph["nodes"][0]
    artifact = request["data_bindings"][node["node_id"] + ".training_data"]
    with _smoke_client(jobs_dir, timeout, transport) as (client, transport_info):
        preflight = client.post("/datasets/validate", json={
            "contract_id": "window-anomaly-v1", "artifact": artifact,
            "parameters": node["parameters"],
        })
        preflight.raise_for_status()
        if not preflight.json()["valid"]:
            raise RuntimeError(f"dataset preflight failed: {preflight.json()}")
        validation = client.post("/model-graphs/validate", json={"graph": graph})
        validation.raise_for_status()
        capability = validation.json().get("delivery_capability", {})
        if capability.get("delivery_type") != "offline_anomaly_detector":
            raise RuntimeError(f"unexpected graph validation: {validation.json()}")
        submit = client.post("/production-orders", json=request)
        submit.raise_for_status()
        reference = submit.json()
        job_id = reference["job_id"]
        info = _wait_terminal(client, job_id, timeout)
        if info["status"] != "succeeded":
            raise RuntimeError(f"anomaly training failed: {info.get('error')}")
        stages = client.get(f"/jobs/{job_id}/stages").json()
        card_response = client.get(f"/jobs/{job_id}/card")
        card_response.raise_for_status()
        card = card_response.json()
        model = client.get(f"/jobs/{job_id}/model")
        model.raise_for_status()
        onnx.checker.check_model(onnx.load_from_string(model.content))
        source = ArtifactRef.from_value(artifact).local_path()
        with np.load(source, allow_pickle=False) as archive:
            windows = archive["test_windows"].astype(np.float32)
            labels = archive["test_labels"].astype(np.int64)
            normal = archive["calibration_windows"].astype(np.float32)
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        output = session.run(None, {"windows": windows.reshape(len(windows), -1)})[0]
        if output.shape != (len(windows), 2) or not np.isfinite(output).all():
            raise RuntimeError("invalid detector output")
        calibration = card["extra"]["calibration"]
        threshold = calibration["threshold"]
        if not np.array_equal(output[:, 1], output[:, 0] > threshold):
            raise RuntimeError("ONNX threshold/flag mismatch")
        normal_scores = session.run(None, {"windows": normal.reshape(len(normal), -1)})[0][:, 0]
        expected = float(np.float32(np.quantile(normal_scores, calibration["quantile"])))
        if (calibration["source"] != "calibration_windows_only" or calibration["sample_count"] != len(normal)
                or not math.isclose(threshold, expected, rel_tol=1e-4, abs_tol=1e-5)):
            raise RuntimeError("card threshold does not match the calibration-only quantile")
        observed = binary_anomaly_report(output[:, 0], labels, threshold)
        if any(not math.isclose(value, card["evaluation"]["summary"][key], abs_tol=1e-12)
               for key, value in observed["metrics"].items()):
            raise RuntimeError("ONNX held-out metrics do not match the model card")
        result = {
            **transport_info,
            "order_id": reference["order_id"], "job_id": job_id, "status": info["status"],
            "device": card["training"]["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "executor": stages[0]["execution_runtime"]["executor"],
            "delivery_type": capability["delivery_type"],
            "split_sizes": card["training"]["split_sizes"],
            "metrics": card["evaluation"]["summary"],
            "threshold": threshold, "confusion_matrix": observed["confusion_matrix"],
            "acceptance_status": info["acceptance_status"],
            "onnx_bytes": len(model.content),
            "scope": ("synthetic smoke only" if artifact.get("metadata", {}).get("synthetic") is True
                      else "offline benchmark; provenance not verified") + "; not engineering accuracy acceptance",
        }
        if candidate_request is not None:
            body = json.loads(candidate_request.read_text(encoding="utf-8"))
            body["device"] = device
            preview = client.post(f"/jobs/{job_id}/candidates/validate", json=body)
            preview.raise_for_status()
            if not preview.json()["eligible"]:
                raise RuntimeError(f"candidate preview failed: {preview.json()}")
            submitted = client.post(f"/jobs/{job_id}/candidates", json=body)
            submitted.raise_for_status()
            child_id = submitted.json()["job_id"]
            child = _wait_terminal(client, child_id, timeout)
            if child["status"] != "succeeded":
                raise RuntimeError(f"candidate failed: {child.get('error')}")
            lineage = child["summary"]["incremental"]
            assessment = child["summary"].get("candidate_assessment")
            if lineage["parent_job_id"] != job_id or lineage["optimizer"] != "new_Adam" or lineage["auto_publish"]:
                raise RuntimeError("invalid candidate initialization")
            if assessment is not None and (assessment["observation_unit"] != "window" or assessment["production_approved"]):
                raise RuntimeError("invalid candidate assessment")
            child_model = client.get(f"/jobs/{child_id}/model")
            child_model.raise_for_status()
            onnx.checker.check_model(onnx.load_from_string(child_model.content))
            parent_after = client.get(f"/jobs/{job_id}/model")
            parent_after.raise_for_status()
            if hashlib.sha256(parent_after.content).digest() != hashlib.sha256(model.content).digest():
                raise RuntimeError("candidate modified parent ONNX")
            result["candidate"] = {"job_id": child_id, "status": child["status"], "device": child["device"],
                                   "optimizer": lineage["optimizer"], "parent_unchanged": True,
                                   "assessment": assessment, "auto_publish": False}
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--candidate-request", type=Path)
    parser.add_argument("--report", type=Path, help="write a new JSON evidence file without overwriting")
    parser.add_argument(
        "--transport", choices=("in-process", "http"), default="in-process",
        help="http starts a dedicated loopback-only uvicorn server and uses real TCP",
    )
    args = parser.parse_args()
    if args.jobs_dir is None:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-anomaly-") as directory:
            result = verify(
                args.request.resolve(), Path(directory), args.timeout, args.device,
                transport=args.transport, candidate_request=args.candidate_request,
            )
    else:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device,
            transport=args.transport, candidate_request=args.candidate_request,
        )
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
