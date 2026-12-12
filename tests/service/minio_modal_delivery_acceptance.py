"""Explicit local MinIO modal early-stop delivery acceptance; never auto-run."""

import argparse
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs
from scripts.verify_minio_production_inputs import verify
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_modal_lifecycle import delivery_registry, files
from tests.service.test_s3_production_inputs import terminal


def network_check(config, request, output, *, credentials, denied_credentials):
    output.mkdir()
    jobs, source, ancestors = output / "jobs", None, {}
    report = {"status": "failed", "checks": [], "production_approved": False,
              "phase": "delivery_sources",
              "http_transport": "two_delivery_failures_TestClient_final_retry_real_loopback_serve",
              "max_epochs": 3, "early_stopping_epoch": 2, "remote_checkpoint_recovery": False}
    try:
        request = deepcopy(request)
        request["idempotency_key"] = "modal-early-stop-delivery"
        request["recipe_snapshot"]["nodes"][0]["parameters"].update(
            epochs=3, early_stopping_patience=1, early_stopping_min_delta=1e6)
        for window in ("onnx", "card"):
            backends = NodeExecutionBackendRegistry()
            backends.register(NodeProcessExecutionBackend(partial(
                delivery_registry, window=window, forbid_updates=source is not None)))
            with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                    jobs_dir=jobs, s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=backends))) as api:
                response = (api.post("/production-orders", json=request) if source is None else
                            api.post(f"/jobs/{source}/retry", json={"idempotency_key": "modal-second-delivery"}))
                assert response.status_code == 202, "modal synthetic delivery source refused"
                target = response.json()["job_id"]
                failed = terminal(api, target)
                assert failed["status"] == "failed" and "synthetic modal delivery replace failure" in failed["error"]
                epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert epochs == ([1, 2] if source is None else [])
                pointer = next((jobs / target / "modal/in_progress").glob("*-resume.json"))
                assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == 2
            assert all(files(jobs / job) == before for job, before in ancestors.items())
            ancestors[target] = files(jobs / target)
            source = target
        report["checks"].append("early_stop_epoch2_then_two_delivery_failures_direct_state_preserved")
        cached = files(config.cache_root)
        report["phase"] = "wrong_scope_retry"
        # open_inputs deliberately rejects these credentials at startup. To
        # exercise the HTTP recheck, reuse the existing wrong-scope adapter seam.
        with S3RemoteArtifactStore.connect(config.profile, **denied_credentials) as store:
            inputs = S3ProductionInputs(S3DatasetMaterializer(config.cache_root, store=store),
                                        approved_sources=config.sources)
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "wrong-scope"})
                assert response.status_code in (409, 422) and len(api.get("/jobs").json()["jobs"]) == 2
        report["checks"].append("wrong_scope_session_cannot_authorize_delivery_recovery")
        report["phase"] = "network_delivery_retry"
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=credentials, source_job_id=source) as api:
            body = {"idempotency_key": "modal-third-delivery"}
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and preview.json()["eligible"]
            response = api.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, "qualified third recovery refused"
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", "early-stop delivery recovery failed"
            assert result["attempt"] == 3 and result["root_job_id"] == next(iter(ancestors))
            assert result["summary"]["resumed_from_epoch"] == 2
            assert result["summary"]["resume_source_job_id"] == source
            assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{target}/model").status_code == 200
            assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            card = api.get(f"/jobs/{target}/card").json()
            assert len(card["training"]["history"]) == 2 and card["training"]["resumed_from_epoch"] == 2
        original = torch.load(jobs / next(iter(ancestors)) / "modal/modal.pt", map_location="cpu", weights_only=True)
        restored = torch.load(jobs / target / "modal/modal.pt", map_location="cpu", weights_only=True)
        assert restored["training_fingerprint"] == original["training_fingerprint"]
        assert restored["config"] == original["config"]
        assert set(restored["state_dict"]) == set(original["state_dict"])
        assert all(torch.equal(value, restored["state_dict"][key]) for key, value in original["state_dict"].items())
        assert all(files(jobs / job) == before for job, before in ancestors.items())
        assert files(config.cache_root) == cached
        report["checks"].extend(["network_http_third_delivery_no_new_epochs_identical_model_state",
                                "all_ancestors_and_s3_cache_unchanged"])
        report.update(status="passed", phase="complete", source_job_id=source, retry_job_id=target,
                      ancestors=list(ancestors), source_files_sha256=ancestors)
    except Exception as exc:
        report["failure_type"] = type(exc).__name__  # No SDK message or credentials.
        raise
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--run-minimal-cpu", required=True, action="store_true")
    args = parser.parse_args()
    try:
        result = verify(config_root=args.config_root.resolve(), output=args.output.resolve(),
                        prefix=args.prefix, expected_image=args.expected_image,
                        component="ModalTruncationCompensator", recovery_verifier=network_check)
    except Exception:
        print("Owned MinIO modal delivery acceptance failed; preserve evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "checks": result["recovery"]["checks"]}))


if __name__ == "__main__":
    main()
