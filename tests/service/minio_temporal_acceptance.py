"""Explicit bounded temporal acceptance at existing HTTP seams, never deployment.

Storage may be the TLS fixture or the owned MinIO; record that identity in the
calling receipt. A recorded synthetic node exit uses TestClient; all four
successful public seams below use the actual loopback serve process.
"""

import hashlib
import json
from copy import deepcopy

import onnx  # native import order; isort: skip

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
from scripts.s3_production_acceptance import bounded_sample, training_parameters
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_retry import _registry


def verify_temporal(config, request, output, *, credentials, denied_credentials):
    expected, data, _ = bounded_sample("TemporalFieldChain")
    if (request["recipe_snapshot"] != expected["recipe_snapshot"] or request.get("device") != "cpu"
            or request.get("initialization_policy") != "fresh" or request.get("requested_delivery_format") != "onnx"
            or set(request["data_bindings"]) != {"pod.snapshots"} or len(config.sources) != 1
            or config.sources[0][0].checksum != "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
            or config.sources[0][0].to_dict() != request["data_bindings"]["pod.snapshots"]):
        raise ValueError("temporal acceptance requires the exact synthetic CPU recipe and pinned source")
    output.mkdir()
    report = {"status": "failed", "checks": [], "production_approved": False,
        "http_transport": "preflight_submit_query_retry_real_loopback_serve",
        "failure_setup_transport": "in_process_TestClient", "storage_identity": "record_separately",
        "checkpoint_storage": "local_persistent_jobs", "remote_checkpoint_recovery": False,
        "max_epochs_per_run": 2, "source_preserved": False}
    try:
        jobs = output / "jobs"
        failed_request = deepcopy(request)
        failed_request["idempotency_key"] = "temporal-minio-recorded-root"
        training_parameters(failed_request)["epochs"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                jobs_dir=jobs, s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=failed_request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert terminal(api, source)["status"] == "failed"
            pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
            assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == 1
        report.update(source_job_id=source, failure_window="recorded_training_node_exit_after_epoch1")
        preserved, cached = snapshot(jobs / source), snapshot(config.cache_root)
        with S3RemoteArtifactStore.connect(config.profile, **denied_credentials) as store:
            denied = S3ProductionInputs(S3DatasetMaterializer(config.cache_root, store=store),
                                        approved_sources=config.sources)
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=denied)) as api:
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "denied-temporal-retry"})
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert len(api.get("/production-orders").json()["orders"]) == 1
        assert snapshot(jobs / source) == preserved and snapshot(config.cache_root) == cached
        report["checks"].append("denied_remote_credentials_reject_retry_despite_retained_cache")
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=credentials, source_job_id=source) as api:
            fresh = deepcopy(request)
            fresh["idempotency_key"] = "temporal-minio-network-fresh"
            preflight = api.post("/production-orders/validate", json=fresh)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            assert len(api.get("/jobs").json()["jobs"]) == 1
            submitted = api.post("/production-orders", json=fresh)
            assert submitted.status_code == 202, submitted.text
            fresh_id = submitted.json()["job_id"]
            fresh_result = terminal(api, fresh_id)
            assert fresh_result["status"] == "succeeded", fresh_result
            assert not fresh_result.get("source_job_id")
            epochs = [event["epoch"] for event in api.get(f"/jobs/{fresh_id}/events").json()
                      if event["event"] == "epoch"]
            assert epochs == [1]
            report.update(fresh_job_id=fresh_id, fresh_epochs=epochs)
            assert api.post("/production-orders", json=fresh).json()["job_id"] == fresh_id
            body = {"idempotency_key": "temporal-minio-network-retry"}
            response = api.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            assert result["root_job_id"] == source and result["attempt"] == 2
            assert result["summary"]["resumed_from_epoch"] == 1
            assert result["summary"]["resume_source_job_id"] == source
            epochs = [event["epoch"] for event in api.get(f"/jobs/{target}/events").json()
                      if event["event"] == "epoch"]
            assert epochs == [2]
            stages = api.get(f"/jobs/{target}/stages").json()
            assert next(item for item in stages if item["node_id"] == "pod")["cache_validation"]["status"] == "hit"
            for job in (fresh_id, target):
                model = api.get(f"/jobs/{job}/model")
                assert model.status_code == 200
                onnx.checker.check_model(model.content)
                report.setdefault("model_sha256", {})[job] = hashlib.sha256(model.content).hexdigest()
                order_id = api.get(f"/jobs/{job}").json()["order_id"]
                order = api.get(f"/production-orders/{order_id}").json()["order"]
                assert order["s3_input_binding"]["source"] == request["data_bindings"]["pod.snapshots"]
            assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            assert len(api.get("/jobs").json()["jobs"]) == 3
            assert len(api.get("/production-orders").json()["orders"]) == 2
            report.update(retry_job_id=target, retry_epochs=epochs)
        assert snapshot(jobs / source) == preserved and snapshot(config.cache_root) == cached
        report["checks"].extend(["real_http_preflight_no_run_then_fresh_one_epoch_delivery",
            "real_http_retry_only_epoch2_completed_pod_reused",
            "real_http_idempotency_original_source_identity_and_onnx_delivery"])
        report.update(status="passed", source_preserved=True)
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report
