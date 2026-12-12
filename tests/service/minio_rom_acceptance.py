"""Owned synthetic ROM stage recovery/fresh through independent network HTTP."""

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
from tests.service.minio_reduction_acceptance import files
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def verify_rom(config, request, output, *, credentials, denied_credentials):
    component = request["recipe_snapshot"]["nodes"][0]["component"]
    if component not in {"KrylovReducer", "BalancedTruncationReducer"}:
        raise ValueError("only independently qualified ROM acceptance")
    output.mkdir()
    report = {"status": "failed", "component": component, "checks": [],
              "execution_mode": "offline_model_reduction", "retry_qualified": False,
              "production_approved": False,
              "http_transport": "two_failed_runs_TestClient_third_retry_and_fresh_real_loopback_serve"}
    jobs = output / "jobs"
    try:
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs)) as api, pytest.MonkeyPatch.context() as patch:
            source = failed_delivery(api, request, patch)
            stage = api.get(f"/jobs/{source}/stages").json()[0]
            source_bundle = Path(stage["artifacts"]["bundle"]).read_bytes()
            original_copy = shutil.copyfile

            def fail_card(src, dst, *args, **kwargs):
                if Path(dst).name == "card.json":
                    raise OSError("synthetic repeated ROM final card delivery failure")
                return original_copy(src, dst, *args, **kwargs)

            with patch.context() as again:
                again.setattr(shutil, "copyfile", fail_card)
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rom-middle"})
                assert response.status_code == 202, response.text
                middle = response.json()["job_id"]
                assert terminal(api, middle)["status"] == "failed"
            middle_stage = api.get(f"/jobs/{middle}/stages").json()[0]
            assert middle_stage["cache_validation"]["status"] == "hit"
            assert Path(middle_stage["artifacts"]["bundle"]).read_bytes() == source_bundle
        before = {job: files(jobs / job) for job in (source, middle)}
        cached = files(config.cache_root)
        try:
            with config.open_inputs(**denied_credentials):
                raise AssertionError("wrong-scope startup unexpectedly allowed")
        except S3ConfigurationError:
            report["checks"].append("wrong_scope_startup_refused")
        with S3RemoteArtifactStore.connect(config.profile, **denied_credentials) as store:
            inputs = S3ProductionInputs(S3DatasetMaterializer(config.cache_root, store=store),
                                        approved_sources=config.sources)
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
                assert api.post(f"/jobs/{source}/retrain", json={
                    "idempotency_key": "rom-denied-fresh", "initialization_policy": "fresh"}).status_code == 422
                assert api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "rom-denied-third"}).status_code == 409
                assert len(api.get("/jobs").json()["jobs"]) == 2
        report["checks"].append("wrong_scope_fresh_refused_no_new_run")
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                credentials=credentials, source_job_id=middle) as api:
            preview = api.post(f"/jobs/{middle}/retry/validate", json={})
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            assert "s3_rom_fitted_state" in preview.json()["checked"]
            retry_body = {"idempotency_key": "rom-owned-stage"}
            retry = api.post(f"/jobs/{middle}/retry", json=retry_body)
            assert retry.status_code == 202, retry.text
            recovered = retry.json()["job_id"]
            recovered_result = terminal(api, recovered)
            assert recovered_result["status"] == "succeeded", recovered_result
            assert recovered_result["summary"]["recovery_mode"] == "completed_stage_only"
            assert recovered_result["summary"]["resume_source_job_id"] == middle
            assert recovered_result["attempt"] == 3 and recovered_result["root_job_id"] == source
            assert api.get(f"/jobs/{recovered}/bundle").content == source_bundle
            assert api.post(f"/jobs/{middle}/retry", json=retry_body).json()["job_id"] == recovered
            assert len(api.get("/jobs").json()["jobs"]) == 3
            report.update(retry_qualified=True, recovered_job_id=recovered, failed_retry_job_id=middle, qualified_attempt=3)
            report["checks"].append("third_run_revalidates_ancestors_idempotent_original_bundle_no_reduction")
            body = {"idempotency_key": "rom-explicit-fresh", "initialization_policy": "fresh"}
            response = api.post(f"/jobs/{source}/retrain", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and not result.get("source_job_id"), result
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["reducer.lti_system"]
            assert order["configuration_source"]["job_id"] == source
            assert api.post(f"/jobs/{source}/retrain", json=body).json()["job_id"] == target
            bundle = api.get(f"/jobs/{target}/bundle")
            assert bundle.status_code == 200
            with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                assert manifest["component"] == component and manifest["bundle_type"] == "state_space_rom"
                assert set(archive.namelist()) == {"manifest.json", "rom.pt", "rom_matrices.npz", "report.json"}
                for name, identity in manifest["files"].items():
                    assert hashlib.sha256(archive.read(name)).hexdigest() == identity["sha256"]
                import torch

                checkpoint = torch.load(io.BytesIO(archive.read("rom.pt")), weights_only=True)
                projection = checkpoint["projection"]
                assert projection["contract_id"] == "rom-projection-v1"
                assert projection["kind"] == ("orthogonal_arnoldi" if component == "KrylovReducer" else "balanced_petrov_galerkin")
                for key in ("left", "right"):
                    assert projection[key].dtype == torch.float64
                    assert projection[key].shape == (8, 4) and torch.isfinite(projection[key]).all()
                assert torch.allclose(projection["left"].T @ projection["right"], torch.eye(4, dtype=torch.float64), atol=1e-8, rtol=1e-8)
                fit_report = json.loads(archive.read("report.json"))
                assert fit_report["projection"] == {"contract_id": "rom-projection-v1", "kind": projection["kind"], "shape": [8, 4], "checkpoint_key": "projection"}
                report["checks"].append("downloaded_new_bundle_retains_actual_projection")
            report.update(source_job_id=source, fresh_job_id=target,
                          bundle_sha256=hashlib.sha256(bundle.content).hexdigest())
            report["checks"].append("explicit_fresh_idempotent_matrix_bundle_with_original_s3_identity")
        assert all(files(jobs / job) == identity for job, identity in before.items())
        assert files(config.cache_root) == cached
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report
