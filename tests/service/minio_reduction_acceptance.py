"""POD's existing bundle/fresh HTTP contract; no pretend epoch recovery."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs
from dsnnml.service.s3_service_config import S3ConfigurationError
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}




def verify_reducer(config, request, output, *, credentials, denied_credentials):
    component = request["recipe_snapshot"]["nodes"][0]["component"]
    if component not in {"PODReducer", "DMDReducer"}:
        raise ValueError("only independently qualified reducer stage recovery")
    output.mkdir()
    report = {"status": "failed", "checks": [], "execution_mode": "offline_fit",
              "retry_qualified": False, "production_approved": False,
              "http_transport": "two_failed_runs_TestClient_third_retry_and_fresh_real_loopback_serve"}
    jobs = output / "jobs"
    try:
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs)) as api, pytest.MonkeyPatch.context() as patch:
            source = failed_delivery(api, request, patch)
            original_stage = api.get(f"/jobs/{source}/stages").json()[0]
            original_bundle = Path(original_stage["artifacts"]["bundle"]).read_bytes()
            original_copy = shutil.copyfile

            def fail_card(source_path, destination, *args, **kwargs):
                if Path(destination).name == "card.json":
                    raise OSError("synthetic repeated final card delivery failure")
                return original_copy(source_path, destination, *args, **kwargs)

            with patch.context() as repeated_failure:
                repeated_failure.setattr(shutil, "copyfile", fail_card)
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "pod-failed-again"})
                assert response.status_code == 202, response.text
                middle = response.json()["job_id"]
                result = terminal(api, middle)
                assert result["status"] == "failed" and "synthetic repeated" in result["error"]
            middle_stage = api.get(f"/jobs/{middle}/stages").json()[0]
            assert middle_stage["cache_validation"]["status"] == "hit"
            assert middle_stage["cache_origin"]["source_job_id"] == source
            assert Path(middle_stage["artifacts"]["bundle"]).read_bytes() == original_bundle
        before = {ancestor: files(jobs / ancestor) for ancestor in (source, middle)}
        cached = files(config.cache_root)
        report["checks"].append("second_delivery_failed_after_owned_stage_reuse_no_child")
        try:
            with config.open_inputs(**denied_credentials):
                raise AssertionError("wrong-scope service startup unexpectedly allowed")
        except S3ConfigurationError:
            report["checks"].append("wrong_scope_startup_refused_before_app_creation")
        # Exercise request-time denial using the public adapter, as in the
        # existing recovery harness. The production startup check stays strict.
        with S3RemoteArtifactStore.connect(config.profile, **denied_credentials) as store:
            inputs = S3ProductionInputs(S3DatasetMaterializer(config.cache_root, store=store),
                                        approved_sources=config.sources)
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
                assert api.post(f"/jobs/{source}/retry", json={"idempotency_key": "pod-denied-retry"}).status_code == 409
                assert api.post(f"/jobs/{source}/retrain", json={
                    "idempotency_key": "pod-denied-fresh", "initialization_policy": "fresh"}).status_code == 422
                assert api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "pod-denied-third"}).status_code == 409
                assert len(api.get("/jobs").json()["jobs"]) == 2
        report["checks"].append("wrong_scope_fresh_refused_without_new_run")
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                credentials=credentials, source_job_id=middle) as api:
            retry_body = {"idempotency_key": "pod-stage-retry"}
            preview = api.post(f"/jobs/{middle}/retry/validate", json=retry_body)
            assert preview.status_code == 200 and preview.json()["eligible"]
            retry = api.post(f"/jobs/{middle}/retry", json=retry_body)
            assert retry.status_code == 202
            resumed = retry.json()["job_id"]
            result = terminal(api, resumed)
            assert result["status"] == "succeeded" and result["summary"]["recovery_mode"] == "completed_stage_only"
            assert result["summary"]["resume_source_job_id"] == middle
            assert result["attempt"] == 3 and result["root_job_id"] == source
            stage = api.get(f"/jobs/{resumed}/stages").json()[0]
            assert stage["cache_validation"]["status"] == "hit" and stage["cache_origin"]["source_job_id"] == middle
            assert api.get(f"/jobs/{resumed}/bundle").content == original_bundle
            assert api.post(f"/jobs/{middle}/retry", json=retry_body).json()["job_id"] == resumed
            report.update(retry_qualified=True, retry_job_id=resumed, failed_retry_job_id=middle,
                          qualified_attempt=3, recovery_mode="completed_stage_only")
            report["checks"].append("third_run_revalidates_both_ancestors_reuses_identical_bundle_without_refit")
            body = {"idempotency_key": "pod-explicit-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{source}/retrain", json=body)
            assert response.status_code == 202
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and not result.get("source_job_id")
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["reducer.snapshots"]
            assert order["configuration_source"]["job_id"] == source
            assert api.post(f"/jobs/{source}/retrain", json=body).json()["job_id"] == target
            bundle = api.get(f"/jobs/{target}/bundle")
            assert bundle.status_code == 200
            with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                assert set(archive.namelist()) == {"manifest.json", "reducer.pt", "report.json"}
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["component"] == component
                for name, identity in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
            report.update(source_job_id=source, fresh_job_id=target,
                          bundle_sha256=hashlib.sha256(bundle.content).hexdigest())
            report["checks"].append("explicit_fresh_idempotent_bundle_with_original_s3_identity")
        assert all(files(jobs / ancestor) == identity for ancestor, identity in before.items())
        assert files(config.cache_root) == cached
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report
