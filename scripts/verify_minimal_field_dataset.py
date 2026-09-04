# ruff: noqa: E402, I001
"""Run the generated minimal field dataset through the real HTTP production chain."""

from __future__ import annotations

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


DEFAULT_REQUEST = (
    ROOT / "sample_data" / "minimal_field_chain" / "production_order.local.json"
)


def _wait_terminal(client: TestClient, job_id: str, timeout: float) -> dict[str, Any]:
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
) -> dict[str, Any]:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["device"] = device
    request["idempotency_key"] = f"minimal-field-chain-{device.replace(':', '-')}"
    app = create_app(jobs_dir=jobs_dir, max_workers=1)
    with TestClient(app) as client:
        graph_response = client.post(
            "/model-graphs/validate",
            json={"graph": request["recipe_snapshot"]},
        )
        graph_response.raise_for_status()
        graph_validation = graph_response.json()
        if not graph_validation.get("valid") or not graph_validation.get(
            "production_ready"
        ):
            raise RuntimeError(f"graph is not production ready: {graph_validation}")

        submit = client.post("/production-orders", json=request)
        if submit.status_code != 202:
            raise RuntimeError(
                f"production order rejected ({submit.status_code}): {submit.text}"
            )
        reference = submit.json()
        info = _wait_terminal(client, reference["job_id"], timeout)
        if info["status"] != "succeeded":
            raise RuntimeError("production job failed: {}".format(info.get("error")))
        acceptance = info.get("acceptance") or {}
        if acceptance.get("status") != "passed" or not acceptance.get("publishable"):
            raise RuntimeError(f"smoke acceptance did not pass: {acceptance}")

        stages_response = client.get("/jobs/{}/stages".format(reference["job_id"]))
        stages_response.raise_for_status()
        stages = stages_response.json()
        expected_components = ["PODReducer", "GNNTopologyModel", "PODDecoder"]
        if [item["component"] for item in stages] != expected_components:
            raise RuntimeError(f"unexpected stages: {stages}")
        if not all(item["status"] == "succeeded" for item in stages):
            raise RuntimeError("one or more stages did not succeed")
        if not all(
            item["execution_runtime"]["executor"] == "node_process"
            for item in stages
        ):
            raise RuntimeError("the explicit chain did not use node_process for all stages")

        card_response = client.get("/jobs/{}/card".format(reference["job_id"]))
        card_response.raise_for_status()
        card = card_response.json()
        if card.get("acceptance") != acceptance:
            raise RuntimeError("job status and model card acceptance results differ")
        model_response = client.get("/jobs/{}/model".format(reference["job_id"]))
        model_response.raise_for_status()
        model = onnx.load_from_string(model_response.content)
        onnx.checker.check_model(model)

        return {
            "order_id": reference["order_id"],
            "job_id": reference["job_id"],
            "status": info["status"],
            "device": info["device"],
            "acceptance_status": acceptance["status"],
            "acceptance_criteria": acceptance["criteria"],
            "execution_shape": info["summary"]["execution_shape"],
            "stages": [
                {
                    "component": item["component"],
                    "executor": item["execution_runtime"]["executor"],
                    "status": item["status"],
                }
                for item in stages
            ],
            "delivery_type": card["model_contract"]["delivery_capability"][
                "delivery_type"
            ],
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
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-field-") as directory:
            result = verify(args.request.resolve(), Path(directory), args.timeout, args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
