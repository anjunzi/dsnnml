"""Owned five-object MinIO identification through an independent HTTP process."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import S3ConfigurationError
from scripts.verify_minio_production_inputs import verify
from tests.service.minio_reduction_acceptance import files
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_identification_retry import failed_retry_delivery
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def network_check(config, request, output, *, credentials, denied_credentials):
    output.mkdir()
    jobs = output / "jobs"
    report = {"status": "failed", "checks": [], "component": "PODIdentification",
              "retry_qualified": False, "production_approved": False,
              "http_transport": "two_failed_sources_TestClient_third_generation_and_new_identification_network_HTTP"}
    try:
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs)) as api, pytest.MonkeyPatch.context() as patch:
            source = failed_delivery(api, request, patch)
            original_stage = api.get(f"/jobs/{source}/stages").json()[0]
            original_sha = original_stage["output_artifacts"]["identification"]["checksum"][7:]
            middle = failed_retry_delivery(api, source, patch)
        before = {key: files(jobs / key) for key in (source, middle)}
        cache = files(config.cache_root)
        with pytest.raises(S3ConfigurationError), config.open_inputs(**denied_credentials):
            pass
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=credentials, source_job_id=middle) as api:
            report["phase"] = "strict_third_generation_recovery"
            preview = api.post(f"/jobs/{middle}/retry/validate", json={})
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            retry_body = {"idempotency_key": "identification-third-generation"}
            retry = api.post(f"/jobs/{middle}/retry", json=retry_body)
            assert retry.status_code == 202, retry.text
            recovered = retry.json()["job_id"]
            result = terminal(api, recovered)
            assert result["status"] == "succeeded", result
            stage = api.get(f"/jobs/{recovered}/stages").json()[0]
            assert stage["cache_origin"]["source_job_id"] == middle
            assert stage["output_artifacts"]["identification"]["artifact_id"] == source + "-identification"
            assert not (jobs / recovered / "pod_identification").exists()
            restored_bundle = api.get(f"/jobs/{recovered}/bundle")
            assert restored_bundle.status_code == 200 and hashlib.sha256(restored_bundle.content).hexdigest() == original_sha
            assert api.get(f"/jobs/{recovered}/card").json()["job_id"] == recovered
            assert api.post(f"/jobs/{middle}/retry", json=retry_body).json()["job_id"] == recovered
            report.update(recovered_job_id=recovered, middle_job_id=middle, retry_qualified=True, recovery_refitted=False)
            report["phase"] = "explicit_new_identification"
            new_request = {**request, "idempotency_key": "identification-explicit-new-order"}
            response = api.post("/production-orders", json=new_request)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            card = api.get(f"/jobs/{job}/card").json()
            assert card["training"]["mode"] == "discrete_affine_least_squares"
            assert card["training"]["training_performed"] is True and card["training"]["basis_fitted"] is False
            assert card["training"]["optimizer_used"] is False
            assert card["evaluation"]["summary"]["evaluation_trajectory_count"] == 2
            assert card["evaluation"]["summary"]["max_output_relative_l2"] < 1e-10
            bundle = api.get(f"/jobs/{job}/bundle")
            assert bundle.status_code == 200
            assert hashlib.sha256(bundle.content).hexdigest() == card["evaluation"]["report"]["artifact_sha256"]
            assert api.post("/production-orders", json=new_request).json()["job_id"] == job
            assert api.post(f"/jobs/{job}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "unsupported"}).status_code == 422
            report.update(job_id=job, source_job_id=source, bundle_sha256=hashlib.sha256(bundle.content).hexdigest())
        assert {key: files(jobs / key) for key in (source, middle)} == before and files(config.cache_root) == cache
        report.update(status="passed", phase="complete", checks=["strict_third_generation_recovery_no_refit", "new_identification_network_http",
                      "five_sources_two_training_two_evaluation", "bundle_report_identity", "idempotent_order",
                      "wrong_scope_refused", "source_and_cache_unchanged"])
    except Exception as exc:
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
                        expected_image=args.expected_image, component="PODIdentification", recovery_verifier=network_check)
    except Exception:
        print("Owned MinIO identification acceptance failed; retained evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["recovery"]["checks"]}))


if __name__ == "__main__":
    main()
