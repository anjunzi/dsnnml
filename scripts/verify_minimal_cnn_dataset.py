# ruff: noqa: E402, I001
"""Verify synthetic CNN grid regression through handlers or owned loopback HTTP."""

from __future__ import annotations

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
from scripts._smoke_http import smoke_client
from scripts.prepare_sample_data import load_verification_order

DEFAULT_REQUEST = ROOT / "sample_data/minimal_cnn_field/production_order.local.json"


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu", *,
    transport: str = "in-process",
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
    with smoke_client(jobs_dir, timeout, transport) as (client, transport_info):
        preflight = client.post("/datasets/validate", json={
            "contract_id": "grid-supervised-v1", "artifact": artifact,
            "parameters": node["parameters"],
        })
        preflight.raise_for_status()
        if not preflight.json()["valid"]:
            raise RuntimeError(f"dataset preflight failed: {preflight.json()}")
        if not isinstance(artifact.get("checksum"), str) or not artifact["checksum"].strip():
            raise RuntimeError("dataset preflight failed: CNN verification requires a dataset checksum")
        validation = client.post("/model-graphs/validate", json={"graph": graph})
        validation.raise_for_status()
        capability = validation.json().get("delivery_capability", {})
        if (
            validation.json().get("execution_shape") != "grid_regression"
            or not validation.json().get("production_ready")
            or capability.get("delivery_type") != "grid_regression_model"
        ):
            raise RuntimeError(f"unexpected graph validation: {validation.json()}")
        order_preflight = client.post("/production-orders/validate", json=request)
        order_preflight.raise_for_status()
        if not order_preflight.json()["submission_ready"]:
            raise RuntimeError(f"production preflight failed: {order_preflight.json()}")
        submit = client.post("/production-orders", json=request)
        submit.raise_for_status()
        reference = submit.json()
        job_id = reference["job_id"]
        deadline = time.monotonic() + timeout
        while True:
            response = client.get(f"/jobs/{job_id}")
            response.raise_for_status()
            info = response.json()
            if info["status"] in {"succeeded", "failed", "canceled"}:
                break
            if time.monotonic() >= deadline:
                client.post(f"/jobs/{job_id}/cancel", json={"reason": "smoke timeout"})
                raise TimeoutError(job_id)
            time.sleep(0.2)
        if info["status"] != "succeeded":
            raise RuntimeError(f"CNN training failed: {info.get('error')}")
        stages_response = client.get(f"/jobs/{job_id}/stages")
        stages_response.raise_for_status()
        stages = stages_response.json()
        if len(stages) != 1 or stages[0]["component"] != "CNNFieldEncoder":
            raise RuntimeError(f"unexpected stages: {stages}")
        card_response = client.get(f"/jobs/{job_id}/card")
        card_response.raise_for_status()
        card = card_response.json()
        model = client.get(f"/jobs/{job_id}/model")
        model.raise_for_status()
        onnx.checker.check_model(onnx.load_from_string(model.content))
        source = ArtifactRef.from_value(artifact).local_path()
        with np.load(source, allow_pickle=False) as archive:
            grids = archive["test_grids"].astype(np.float32)
            targets = archive["test_targets"].astype(np.float32)
            train_mean = archive["train_targets"].mean(axis=0, dtype=np.float64)
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        flat = grids.reshape(len(grids), -1)
        predictions = session.run(None, {input_name: flat})[0]
        if predictions.shape != targets.shape or not np.isfinite(predictions).all():
            raise RuntimeError("invalid CNN regression output")
        single = session.run(None, {input_name: flat[:1]})[0]
        np.testing.assert_allclose(single, predictions[:1], rtol=1e-5, atol=1e-5)
        comparison = {}
        for index, variable in enumerate(card["output_variables"]):
            expected_rmse = float(np.sqrt(np.mean((predictions[:, index] - targets[:, index]) ** 2)))
            actual_rmse = card["evaluation"]["per_variable"][variable]["rmse"]
            if not math.isclose(expected_rmse, actual_rmse, rel_tol=1e-5, abs_tol=1e-5):
                raise RuntimeError(f"ONNX/model-card RMSE mismatch for {variable}")
            actual = targets[:, index].astype(np.float64)
            error = predictions[:, index].astype(np.float64) - actual
            baseline = train_mean[index] - actual
            comparison[variable] = dict(cnn_mae=float(np.abs(error).mean()), cnn_rmse=expected_rmse,
                train_mean_mae=float(np.abs(baseline).mean()), train_mean_rmse=float(np.sqrt(np.square(baseline).mean())))
        return {
            **transport_info,
            "order_id": reference["order_id"], "job_id": job_id, "status": info["status"],
            "device": card["training"]["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "executor": stages[0]["execution_runtime"]["executor"],
            "delivery_type": capability["delivery_type"],
            "split_sizes": card["training"]["split_sizes"],
            "input_grid_shape": list(grids.shape[1:]), "output_count": int(targets.shape[1]),
            "metrics": card["evaluation"]["summary"],
            "acceptance_status": info["acceptance_status"], "onnx_bytes": len(model.content),
            "comparison_vs_train_mean": comparison, "onnx_sha256": hashlib.sha256(model.content).hexdigest(),
            "dataset_checksum": artifact["checksum"],
            "scope": ("synthetic smoke only" if artifact.get("metadata", {}).get("synthetic") is True
                      else "offline grid regression benchmark") + "; not engineering accuracy acceptance",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report", type=Path, help="write a new JSON evidence file without overwriting")
    parser.add_argument(
        "--transport", choices=("in-process", "http"), default="in-process",
        help="http starts an owned loopback-only service using real TCP",
    )
    args = parser.parse_args()
    if args.jobs_dir is None:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-cnn-") as directory:
            result = verify(
                args.request.resolve(), Path(directory), args.timeout, args.device,
                transport=args.transport,
            )
    else:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device,
            transport=args.transport,
        )
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report is not None:
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
