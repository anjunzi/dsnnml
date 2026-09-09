# ruff: noqa: E402, I001
"""Verify the offline Transformer sample in-process or through isolated loopback HTTP."""

from __future__ import annotations

import argparse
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
from scripts._smoke_http import smoke_client as _smoke_client

DEFAULT_REQUEST = (
    ROOT / "sample_data/minimal_transformer_anomaly/production_order.local.json"
)


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu", *,
    transport: str = "in-process",
) -> dict:
    if transport not in {"in-process", "http"}:
        raise ValueError("transport must be in-process or http")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    request = json.loads(request_path.read_text(encoding="utf-8"))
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
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        output = session.run(None, {"windows": windows.reshape(len(windows), -1)})[0]
        if output.shape != (len(windows), 2) or not np.isfinite(output).all():
            raise RuntimeError("invalid detector output")
        if not np.array_equal(output[:, 1], output[:, 0] > card["extra"]["calibration"]["threshold"]):
            raise RuntimeError("ONNX threshold/flag mismatch")
        return {
            **transport_info,
            "order_id": reference["order_id"], "job_id": job_id, "status": info["status"],
            "device": card["training"]["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "executor": stages[0]["execution_runtime"]["executor"],
            "delivery_type": capability["delivery_type"],
            "split_sizes": card["training"]["split_sizes"],
            "metrics": card["evaluation"]["summary"],
            "acceptance_status": info["acceptance_status"],
            "onnx_bytes": len(model.content),
            "scope": "synthetic smoke only; not engineering accuracy acceptance",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--transport", choices=("in-process", "http"), default="in-process",
        help="http starts a dedicated loopback-only uvicorn server and uses real TCP",
    )
    args = parser.parse_args()
    if args.jobs_dir is None:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-anomaly-") as directory:
            result = verify(
                args.request.resolve(), Path(directory), args.timeout, args.device,
                transport=args.transport,
            )
    else:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device,
            transport=args.transport,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
