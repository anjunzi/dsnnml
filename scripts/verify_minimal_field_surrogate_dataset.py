# ruff: noqa: E402, I001
"""Run the fixed FieldSurrogate sample through the real HTTP production chain."""

from __future__ import annotations
import typing as _typing

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import onnx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.service.app import create_app
from scripts.prepare_sample_data import load_verification_order

DEFAULT_REQUEST = (
    ROOT / "sample_data" / "minimal_field_surrogate" / "production_order.local.json"
)


def _wait_terminal(client: TestClient, job_id: str, timeout: float) -> _typing.Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        response.raise_for_status()
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.2)
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu"
) -> _typing.Dict[str, Any]:
    request = load_verification_order(request_path)
    request["device"] = device
    request["idempotency_key"] = f"minimal-field-surrogate-{device.replace(':', '-')}"
    app = create_app(jobs_dir=jobs_dir, max_workers=1)
    with TestClient(app) as client:
        graph = client.post(
            "/model-graphs/validate", json={"graph": request["recipe_snapshot"]}
        )
        graph.raise_for_status()
        if not graph.json().get("production_ready"):
            raise RuntimeError(f"graph is not production ready: {graph.json()}")
        submit = client.post("/production-orders", json=request)
        if submit.status_code != 202:
            raise RuntimeError(f"production order rejected: {submit.text}")
        reference = submit.json()
        info = _wait_terminal(client, reference["job_id"], timeout)
        if info["status"] != "succeeded":
            raise RuntimeError(f"production job failed: {info.get('error')}")

        stages = client.get(f"/jobs/{reference['job_id']}/stages").json()
        if [item["component"] for item in stages] != ["FieldSurrogate"]:
            raise RuntimeError(f"unexpected stages: {stages}")
        stage = stages[0]
        if stage["execution_runtime"]["executor"] != "node_process":
            raise RuntimeError("FieldSurrogate did not use node_process")
        card_response = client.get(f"/jobs/{reference['job_id']}/card")
        card_response.raise_for_status()
        card = card_response.json()
        if card["architecture"] != "FieldSurrogate":
            raise RuntimeError(f"unexpected model architecture: {card['architecture']}")
        expected_internal = ["PODReducer", "LSTMBlackbox", "RBFLifter"]
        if card["extra"]["internal_components"] != expected_internal:
            raise RuntimeError("FieldSurrogate internal component declaration changed")
        model_response = client.get(f"/jobs/{reference['job_id']}/model")
        model_response.raise_for_status()
        onnx.checker.check_model(onnx.load_from_string(model_response.content))
        return {
            "order_id": reference["order_id"],
            "job_id": reference["job_id"],
            "status": info["status"],
            "device": info["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "component": stage["component"],
            "executor": stage["execution_runtime"]["executor"],
            "internal_components": expected_internal,
            "onnx_bytes": len(model_response.content),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--device", default="cpu", help="cpu, gpu, cuda, or cuda:N")
    args = parser.parse_args()
    if args.jobs_dir is not None:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device
        )
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-surrogate-") as directory:
            result = verify(args.request.resolve(), Path(directory), args.timeout, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
