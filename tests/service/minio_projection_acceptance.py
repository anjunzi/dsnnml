"""Owned MinIO projection with three-generation strict network HTTP recovery."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.verify_minio_production_inputs import verify
from tests.service.minio_reduction_acceptance import files
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_projection_stage_retry import fail_retry_delivery


def network_check(config, request, output, *, credentials, denied_credentials):
    output.mkdir()
    jobs = output / "jobs"
    report = {"status": "failed", "checks": [], "training_performed": False,
              "retry_qualified": False, "production_approved": False,
              "http_transport": "two_failed_runs_TestClient_third_retry_real_loopback_serve"}
    try:
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs)) as api, pytest.MonkeyPatch.context() as patch:
            source = failed_delivery(api, request, patch)
            middle = fail_retry_delivery(api, source, patch)
        before = {job: files(jobs / job) for job in (source, middle)}
        cache = files(config.cache_root)
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=credentials, source_job_id=middle) as api:
            preview = api.post(f"/jobs/{middle}/retry/validate", json={})
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            assert "s3_projection_ancestor_stages" in preview.json()["checked"]
            retry_body = {"idempotency_key": "projection-qualified-third"}
            retry = api.post(f"/jobs/{middle}/retry", json=retry_body)
            assert retry.status_code == 202, retry.text
            recovered = retry.json()["job_id"]
            result = terminal(api, recovered)
            assert result["status"] == "succeeded", result
            assert result["attempt"] == 3 and result["root_job_id"] == source
            assert result["summary"]["recovery_mode"] == "completed_stage_only"
            assert not (jobs / recovered / "pod_projection").exists()
            recovered_bundle = api.get(f"/jobs/{recovered}/bundle")
            assert recovered_bundle.status_code == 200
            assert hashlib.sha256(recovered_bundle.content).hexdigest() == request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"]
            assert api.post(f"/jobs/{middle}/retry", json=retry_body).json()["job_id"] == recovered
            assert api.get(f"/jobs/{recovered}/card").json()["job_id"] == recovered
            assert len(api.get("/jobs").json()["jobs"]) == 3
            report["phase"] = "additional_new_order_preflight"
            new_request = {**request, "idempotency_key": "projection-explicit-new-order"}
            preview = api.post("/production-orders/validate", json=new_request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            response = api.post("/production-orders", json=new_request)
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            assert terminal(api, job_id)["status"] == "succeeded"
            bundle = api.get(f"/jobs/{job_id}/bundle")
            assert bundle.status_code == 200
            assert hashlib.sha256(bundle.content).hexdigest() == request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"]
            assert api.post("/production-orders", json=new_request).json()["job_id"] == job_id
            assert api.get(f"/jobs/{job_id}/card").json()["training"]["training_performed"] is False
            assert api.post(f"/jobs/{job_id}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "not-training"}).status_code == 422
            report.update(job_id=job_id, source_job_id=source, failed_retry_job_id=middle,
                          recovered_job_id=recovered, qualified_attempt=3, retry_qualified=True,
                          bundle_sha256=hashlib.sha256(bundle.content).hexdigest())
        assert {job: files(jobs / job) for job in (source, middle)} == before and files(config.cache_root) == cache
        report.update(status="passed", checks=["third_retry_preserves_ancestors_no_rebuild", "new_projection_network_http",
                      "bundle_identity_and_no_training", "idempotent_order", "source_and_cache_unchanged"])
    except Exception as exc:
        # Exception text/locals may contain credentials; record only its type.
        report["failure_type"] = type(exc).__name__
        raise
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--run-minimal-cpu", action="store_true", required=True)
    args = parser.parse_args()
    try:
        result = verify(config_root=args.config_root.resolve(), output=args.output.resolve(), prefix=args.prefix,
                        expected_image=args.expected_image, component="PODProjection", recovery_verifier=network_check)
    except Exception:
        print("Owned MinIO projection acceptance failed; retained evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["recovery"]["checks"]}))


if __name__ == "__main__":
    main()
