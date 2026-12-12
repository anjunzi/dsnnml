"""Bounded fixed three-file projection acceptance; no epochs or fresh training."""

import hashlib
import json
import time
from copy import deepcopy

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from examples.pod_projection_preflight.prepare_request import build_request


def terminal(api, job_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        result = api.get(f"/jobs/{job_id}")
        assert result.status_code == 200
        status = result.json()
        if status["status"] in {"succeeded", "failed", "canceled"}:
            return status
        time.sleep(.1)
    raise AssertionError("bounded projection did not reach a terminal state")


def projection_sample(root):
    build_request(root)
    request = json.loads((root / "production-order.json").read_text("utf-8"))
    request.update(initialization_policy="runtime_policy", idempotency_key="s3-projection-acceptance")
    return request, {"pod." + role: root / (role + ".npz") for role in ("source", "basis", "trajectory")}


def verify_projection_input(config, request, output, *, credentials):
    output.mkdir()
    expected, data = projection_sample(output / "bounded-reference")
    if (request["recipe_snapshot"] != expected["recipe_snapshot"] or request.get("device") != "cpu"
            or request.get("initialization_policy") != "runtime_policy" or len(config.sources) != 3
            or set(request["data_bindings"]) != set(data)):
        raise ValueError("acceptance requires the tiny fixed projection recipe")
    for name, ref in request["data_bindings"].items():
        canonical = deepcopy(ref)
        canonical["uri"] = expected["data_bindings"][name]["uri"]
        if canonical != expected["data_bindings"][name]:
            raise ValueError("acceptance requires fixed synthetic source/basis/trajectory identities")
    report = {"status": "failed", "component": "PODProjection", "checks": [], "execution_mode": "source_operator_projection",
              "training_performed": False, "retry_qualified": False, "production_approved": False,
              "http_transport": "in_process_TestClient"}
    try:
        jobs = output / "jobs"
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            assert terminal(api, job_id)["status"] == "succeeded"
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            evidence = order["s3_input_binding"]
            assert evidence["contract"] == "s3-production-input-bindings-v3" and len(evidence["bindings"]) == 3
            for entry in evidence["bindings"]:
                assert entry["source"] == request["data_bindings"][entry["binding_name"]]
            card = api.get(f"/jobs/{job_id}/card").json()
            assert card["training"]["training_performed"] is False
            bundle = api.get(f"/jobs/{job_id}/bundle")
            assert bundle.status_code == 200
            digest = hashlib.sha256(bundle.content).hexdigest()
            assert digest == request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"]
            assert api.post(f"/jobs/{job_id}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "not-training"}).status_code == 422
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == job_id
        report.update(status="passed", job_id=job_id, bundle_sha256=digest)
        report["checks"] = ["three_fixed_s3_sources_bound", "projection_identity_matches_trajectory", "no_training_or_fresh", "reopen_idempotent"]
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report
