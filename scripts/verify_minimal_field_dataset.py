# ruff: noqa: E402, I001
"""Run the generated minimal field dataset through the real HTTP production chain."""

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
from typing import Any

import onnx
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.domain.artifacts import ArtifactRef
from scripts._smoke_http import smoke_client
from scripts.prepare_sample_data import load_verification_order


DEFAULT_REQUEST = (
    ROOT / "sample_data" / "minimal_field_chain" / "production_order.local.json"
)


def _wait_terminal(client, job_id: str, timeout: float) -> _typing.Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        response.raise_for_status()
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.2)
    client.post(f"/jobs/{job_id}/cancel", json={"reason": "field smoke timeout"})
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu", *,
    transport: str = "in-process", candidate_request: _typing.Union[Path, None] = None,
) -> _typing.Dict[str, Any]:
    if transport not in {"in-process", "http"} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("valid transport and finite positive timeout are required")
    request = load_verification_order(request_path)
    request["device"] = device
    request["idempotency_key"] = f"minimal-field-chain-{device.replace(':', '-')}"
    with smoke_client(jobs_dir, timeout, transport) as (client, transport_info):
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

        result = {
            **transport_info,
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
            "scope": "synthetic smoke only; not engineering accuracy or release approval",
        }
        parent_physics = info["summary"].get("physics_contract")
        if info["summary"].get("pinn_enabled") and (
                not parent_physics or card.get("physics", {}).get("physics_contract") != parent_physics):
            raise RuntimeError("ordinary PINN parent did not publish consistent physics evidence")
        if parent_physics is not None:
            result["physics_contract"] = parent_physics
        if candidate_request is not None:
            value = json.loads(candidate_request.read_text(encoding="utf-8"))
            value["device"] = device
            job = reference["job_id"]
            preview = client.post(f"/jobs/{job}/candidates/validate", json=value)
            preview.raise_for_status()
            if not preview.json()["eligible"]:
                raise RuntimeError(f"candidate preflight failed: {preview.json()}")
            submitted = client.post(f"/jobs/{job}/candidates", json=value)
            submitted.raise_for_status()
            child = submitted.json()["job_id"]
            candidate = _wait_terminal(client, child, timeout)
            if candidate["status"] != "succeeded":
                raise RuntimeError(f"candidate failed: {candidate.get('error')}")
            lineage = candidate["summary"]["incremental"]
            if lineage["parent_job_id"] != job or lineage["pod_policy"] != "frozen_parent_basis_and_mean" or lineage["auto_publish"]:
                raise RuntimeError("invalid candidate lineage")
            delivered = client.get(f"/jobs/{child}/model")
            delivered.raise_for_status()
            onnx.checker.check_model(onnx.load_from_string(delivered.content))
            with np.load(ArtifactRef.from_value(value["artifact"]).local_path(), allow_pickle=False) as archive:
                conditions, fields = archive["conditions"], archive["fields"]
            session = ort.InferenceSession(delivered.content, providers=["CPUExecutionProvider"])
            predicted = session.run(None, {session.get_inputs()[0].name: conditions.astype(np.float32)})[0]
            if predicted.shape != fields.shape or not np.isfinite(predicted).all():
                raise RuntimeError("candidate ONNX does not produce finite complete fields")
            card_response = client.get(f"/jobs/{child}/card")
            card_response.raise_for_status()
            card = card_response.json()
            if card["training"]["incremental"] != lineage:
                raise RuntimeError("candidate model card lineage mismatch")
            if parent_physics is not None and (
                    lineage.get("physics_contract") != parent_physics
                    or card.get("physics", {}).get("physics_contract") != parent_physics
                    or candidate["summary"].get("physics_contract") != parent_physics):
                raise RuntimeError("candidate changed or lost frozen physics evidence")
            assessment = candidate["summary"].get("candidate_assessment")
            if value.get("assessment") is not None:
                if (not assessment or assessment["observation_unit"] != "field_sample" or assessment["production_approved"]
                        or card["evaluation"].get("candidate_assessment") != assessment):
                    raise RuntimeError("candidate assessment missing or inconsistent")
                if parent_physics is not None and (
                        assessment.get("physics_contract") != parent_physics
                        or any("physics_diagnostics" not in details for details in assessment["datasets"].values())):
                    raise RuntimeError("candidate paired physics diagnostics missing")
            unchanged = client.get(f"/jobs/{job}/model")
            unchanged.raise_for_status()
            if hashlib.sha256(unchanged.content).digest() != hashlib.sha256(model_response.content).digest():
                raise RuntimeError("candidate modified parent ONNX")
            result["candidate"] = {"job_id": child, "status": candidate["status"], "device": candidate["device"],
                                   "parent_unchanged": True, "pod_policy": lineage["pod_policy"],
                                   "assessment": assessment, "auto_publish": False, "onnx_bytes": len(delivered.content)}
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--device", default="cpu", help="cpu, gpu, cuda, or cuda:N")
    parser.add_argument("--transport", choices=("in-process", "http"), default="in-process")
    parser.add_argument("--candidate-request", type=Path)
    args = parser.parse_args()

    if args.jobs_dir is not None:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device,
            transport=args.transport, candidate_request=args.candidate_request,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-field-") as directory:
            result = verify(args.request.resolve(), Path(directory), args.timeout, args.device,
                            transport=args.transport, candidate_request=args.candidate_request)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
