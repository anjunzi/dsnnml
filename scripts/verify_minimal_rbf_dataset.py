# ruff: noqa: E402, I001
"""Run the standalone RBFLifter sample through the real HTTP chain."""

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
    ROOT / "sample_data" / "minimal_rbf_reconstruction" / "production_order.local.json"
)


def _wait(client: TestClient, job_id: str, timeout: float) -> _typing.Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        response.raise_for_status()
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.2)
    raise TimeoutError(job_id)


def verify(request_path: Path, jobs_dir: Path, timeout: float) -> _typing.Dict[str, Any]:
    request = load_verification_order(request_path)
    app = create_app(jobs_dir=jobs_dir, max_workers=1)
    with TestClient(app) as client:
        validation = client.post(
            "/model-graphs/validate", json={"graph": request["recipe_snapshot"]}
        )
        validation.raise_for_status()
        if validation.json().get("execution_shape") != "reconstruction":
            raise RuntimeError(f"unexpected graph validation: {validation.json()}")
        submit = client.post("/production-orders", json=request)
        if submit.status_code != 202:
            raise RuntimeError(f"production order rejected: {submit.text}")
        reference = submit.json()
        info = _wait(client, reference["job_id"], timeout)
        if info["status"] != "succeeded":
            raise RuntimeError(f"production job failed: {info.get('error')}")
        stages = client.get(f"/jobs/{reference['job_id']}/stages").json()
        if len(stages) != 1 or stages[0]["component"] != "RBFLifter":
            raise RuntimeError(f"unexpected stages: {stages}")
        card = client.get(f"/jobs/{reference['job_id']}/card").json()
        model = client.get(f"/jobs/{reference['job_id']}/model")
        model.raise_for_status()
        onnx.checker.check_model(onnx.load_from_string(model.content))
        return {
            "order_id": reference["order_id"],
            "job_id": reference["job_id"],
            "status": info["status"],
            "execution_shape": info["summary"]["execution_shape"],
            "component": stages[0]["component"],
            "executor": stages[0]["execution_runtime"]["executor"],
            "source_points": card["extra"]["source_points"],
            "target_points": card["extra"]["target_points"],
            "relative_l2": info["summary"]["relative_l2"],
            "onnx_bytes": len(model.content),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    if args.jobs_dir is not None:
        result = verify(args.request.resolve(), args.jobs_dir.resolve(), args.timeout)
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-rbf-") as directory:
            result = verify(args.request.resolve(), Path(directory), args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
