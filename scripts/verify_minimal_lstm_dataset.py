# ruff: noqa: E402, I001
"""Run the generated minimal LSTMBlackbox dataset through the real HTTP chain."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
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
    ROOT / "sample_data" / "minimal_lstm_blackbox" / "production_order.local.json"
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
    # This verifier owns the job: cancel on timeout so TestClient shutdown does
    # not wait forever on an uncooperative node with no configured run deadline.
    client.post(f"/jobs/{job_id}/cancel", json={"reason": "minimal LSTM verifier timed out"})
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def verify(
    request_path: Path,
    jobs_dir: Path,
    timeout: float,
    device: str = "cpu",
    candidate_request: _typing.Union[Path, None] = None,
) -> _typing.Dict[str, Any]:
    request = load_verification_order(request_path)
    request["device"] = device
    request["idempotency_key"] = request["idempotency_key"] + "-" + device.replace(":", "-")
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
            raise RuntimeError(f"production job failed: {info.get('error')}")

        stages_response = client.get(f"/jobs/{reference['job_id']}/stages")
        stages_response.raise_for_status()
        stages = stages_response.json()
        if len(stages) != 1 or stages[0]["component"] != "LSTMBlackbox":
            raise RuntimeError(f"unexpected stages: {stages}")
        stage = stages[0]
        if stage["status"] != "succeeded":
            raise RuntimeError("LSTMBlackbox stage did not succeed")
        if stage["execution_runtime"]["executor"] != "node_process":
            raise RuntimeError("LSTMBlackbox did not use node_process")

        events_response = client.get(f"/jobs/{reference['job_id']}/events")
        events_response.raise_for_status()
        events = events_response.json()
        if events[0]["event"] != "run_start" or events[-1]["event"] != "run_end":
            raise RuntimeError("event stream does not contain complete run boundaries")

        card_response = client.get(f"/jobs/{reference['job_id']}/card")
        card_response.raise_for_status()
        card = card_response.json()
        if card["architecture"] != "LSTMBlackbox":
            raise RuntimeError(f"unexpected model architecture: {card['architecture']}")
        model_response = client.get(f"/jobs/{reference['job_id']}/model")
        model_response.raise_for_status()
        model = onnx.load_from_string(model_response.content)
        onnx.checker.check_model(model)

        result = {
            "order_id": reference["order_id"],
            "job_id": reference["job_id"],
            "status": info["status"],
            "device": info["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "stage": {
                "component": stage["component"],
                "executor": stage["execution_runtime"]["executor"],
                "status": stage["status"],
            },
            "architecture": card["architecture"],
            "pinn_enabled": card["physics"]["pinn_enabled"],
            "delivery_type": card["model_contract"]["delivery_capability"][
                "delivery_type"
            ],
            "onnx_bytes": len(model_response.content),
        }
        if candidate_request is not None:
            body = json.loads(candidate_request.read_text(encoding="utf-8"))
            body["idempotency_key"] = body["idempotency_key"] + "-" + device.replace(":", "-")
            parent_id = reference["job_id"]
            preview = client.post(f"/jobs/{parent_id}/candidates/validate", json=body)
            preview.raise_for_status()
            if not preview.json()["eligible"]:
                raise RuntimeError(f"candidate preview failed: {preview.json()}")
            submitted = client.post(f"/jobs/{parent_id}/candidates", json=body)
            submitted.raise_for_status()
            child_id = submitted.json()["job_id"]
            child = _wait_terminal(client, child_id, timeout)
            if child["status"] != "succeeded":
                raise RuntimeError(f"candidate failed: {child.get('error')}")
            lineage = child["summary"]["incremental"]
            assessment = child["summary"]["candidate_assessment"]
            if lineage["parent_job_id"] != parent_id or lineage["optimizer"] != "new_AdamW" or lineage["auto_publish"]:
                raise RuntimeError("candidate initialization or approval contract is invalid")
            if assessment["state_reset"] != "each_window" or assessment["production_approved"]:
                raise RuntimeError("candidate assessment contract is invalid")
            child_model = client.get(f"/jobs/{child_id}/model")
            child_model.raise_for_status()
            onnx.checker.check_model(onnx.load_from_string(child_model.content))
            parent_after = client.get(f"/jobs/{parent_id}/model")
            parent_after.raise_for_status()
            if hashlib.sha256(parent_after.content).digest() != hashlib.sha256(model_response.content).digest():
                raise RuntimeError("candidate changed parent ONNX")
            result["candidate"] = {"job_id": child_id, "status": child["status"], "device": child["device"],
                                   "optimizer": lineage["optimizer"], "assessment_scope": assessment["scope"],
                                   "state_reset": assessment["state_reset"], "parent_unchanged": True,
                                   "datasets": {key: {"window_count": value["window_count"], "sample_count": value["sample_count"]}
                                                for key, value in assessment["datasets"].items()},
                                   "auto_publish": False}
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--candidate-request", type=Path, help="Optional generated LSTM candidate request; verifies the parent-to-candidate API chain.")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Training device: cpu, gpu, cuda, or cuda:N.",
    )
    args = parser.parse_args()

    if args.jobs_dir is not None:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device, args.candidate_request
        )
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-lstm-") as directory:
            result = verify(args.request.resolve(), Path(directory), args.timeout, args.device, args.candidate_request)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
