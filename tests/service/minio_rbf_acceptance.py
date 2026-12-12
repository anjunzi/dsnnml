"""Explicit isolated MinIO RBF CPU acceptance; never collected automatically."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import S3ConfigurationError
from scripts.verify_minio_production_inputs import verify
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf import fail_final_card
from tests.service.test_s3_rbf_stage import snapshot


def network_check(config, request, output, *, credentials, denied_credentials):
    output.mkdir()
    jobs = output / "jobs"
    report = {"status": "failed", "component": "RBFLifter", "production_approved": False,
              "remote_checkpoint_recovery": False,
              "http_transport": "two_delivery_failures_TestClient_third_retry_and_fresh_network_HTTP"}
    try:
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs)) as api, pytest.MonkeyPatch.context() as patch:
            source = fail_final_card(api, request, patch)
            stage = api.get(f"/jobs/{source}/stages").json()[0]
            digest = stage["output_artifacts"]["dense_field"]["checksum"][7:]
            middle = fail_final_card(api, request, patch, source=source)
        before = {job: snapshot(jobs / job) for job in (source, middle)}
        cache = snapshot(config.cache_root)
        with pytest.raises(S3ConfigurationError), config.open_inputs(**denied_credentials):
            pass
        report["phase"] = "network_recovery"
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=credentials, source_job_id=middle) as api:
            body = {"idempotency_key": "rbf-third-network"}
            preview = api.post(f"/jobs/{middle}/retry/validate", json=body)
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            response = api.post(f"/jobs/{middle}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and result["attempt"] == 3, result
            model = api.get(f"/jobs/{target}/model")
            assert model.status_code == 200 and hashlib.sha256(model.content).hexdigest() == digest
            restored = api.get(f"/jobs/{target}/stages").json()[0]
            assert restored["output_artifacts"]["dense_field"]["artifact_id"] == f"{source}:lifter:dense_field"
            assert restored["cache_origin"]["source_job_id"] == middle
            assert not (jobs / target / "rbf").exists()
            assert api.post(f"/jobs/{middle}/retry", json=body).json()["job_id"] == target
            report["phase"] = "explicit_fresh"
            response = api.post(f"/jobs/{target}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "rbf-fresh-network"})
            assert response.status_code == 202, response.text
            fresh = response.json()["job_id"]
            result = terminal(api, fresh)
            assert result["status"] == "succeeded" and not result.get("source_job_id"), result
            new_stage = api.get(f"/jobs/{fresh}/stages").json()[0]
            assert new_stage["output_artifacts"]["dense_field"]["artifact_id"] == f"{fresh}:lifter:dense_field"
        assert all(snapshot(jobs / job) == saved for job, saved in before.items()) and snapshot(config.cache_root) == cache
        report.update(status="passed", phase="complete", source_job_id=source, middle_job_id=middle,
            recovered_job_id=target, fresh_job_id=fresh, checks=["third_generation_network_retry_no_refit",
                "original_model_identity_and_bytes", "explicit_fresh_new_identity", "source_and_cache_unchanged",
                "wrong_scope_refused_at_client_startup"], retry_qualified=True)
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
            expected_image=args.expected_image, component="RBFLifter", recovery_verifier=network_check)
    except Exception:
        print("Owned MinIO RBF acceptance failed; preserve evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["recovery"]["checks"]}))


if __name__ == "__main__":
    main()
