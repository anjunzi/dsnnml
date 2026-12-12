"""Bounded five-object fixed-basis identification acceptance, not epoch training."""

import hashlib
import json
from copy import deepcopy

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from examples.pod_identification_preflight.prepare_request import build_request
from scripts.s3_projection_acceptance import terminal


def identification_sample(root):
    build_request(root, trajectories_per_role=2)
    request = json.loads((root / "production-order.json").read_text("utf-8"))
    request.update(initialization_policy="runtime_policy", idempotency_key="s3-identification-acceptance")
    return request, {name: ArtifactRef.from_value(ref).local_path() for name, ref in request["data_bindings"].items()}


def verify_identification_input(config, request, output, *, credentials):
    output.mkdir()
    expected, data = identification_sample(output / "bounded-reference")
    if (request["recipe_snapshot"] != expected["recipe_snapshot"] or request.get("device") != "cpu"
            or request.get("initialization_policy") != "runtime_policy" or len(config.sources) != 5
            or request.get("requested_delivery_format") != "bundle"
            or set(request["data_bindings"]) != set(data)):
        raise ValueError("acceptance requires the tiny fixed five-object identification recipe")
    for name, ref in request["data_bindings"].items():
        canonical = deepcopy(ref)
        canonical["uri"] = expected["data_bindings"][name]["uri"]
        if canonical != expected["data_bindings"][name]:
            raise ValueError("acceptance requires fixed synthetic basis and four trajectory identities")
    report = {"status": "failed", "component": "PODIdentification", "checks": [],
              "execution_mode": "discrete_affine_least_squares", "training_performed": True,
              "basis_fitted": False, "optimizer_used": False, "retry_qualified": False,
              "production_approved": False, "http_transport": "in_process_TestClient"}
    try:
        jobs = output / "jobs"
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            result = terminal(api, job_id)
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            evidence = order["s3_input_binding"]
            assert evidence["contract"] == "s3-production-input-bindings-v4" and len(evidence["bindings"]) == 5
            for entry in evidence["bindings"]:
                assert entry["source"] == request["data_bindings"][entry["binding_name"]]
            card = api.get(f"/jobs/{job_id}/card").json()
            assert card["training"]["training_performed"] is True and card["training"]["basis_fitted"] is False
            assert card["training"]["optimizer_used"] is False
            evaluation = card["evaluation"]
            assert evaluation["summary"]["evaluation_trajectory_count"] == 2
            assert evaluation["summary"]["max_output_relative_l2"] < 1e-10
            assert len(evaluation["report"]["training"]) == 2
            bundle = api.get(f"/jobs/{job_id}/bundle")
            assert bundle.status_code == 200
            digest = hashlib.sha256(bundle.content).hexdigest()
            assert digest == evaluation["report"]["artifact_sha256"]
            assert api.post(f"/jobs/{job_id}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "unsupported"}).status_code == 422
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == job_id
        report.update(status="passed", job_id=job_id, bundle_sha256=digest,
                      checks=["five_fixed_s3_sources", "two_training_two_evaluation", "fixed_basis_no_optimizer",
                              "bundle_report_identity", "reopen_idempotent"])
    except Exception as exc:
        report["failure_type"] = type(exc).__name__
        raise
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report
