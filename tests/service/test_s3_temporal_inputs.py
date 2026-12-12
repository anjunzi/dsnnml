"""Restricted temporal S3 inputs through the original production HTTP interfaces."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_retry import _registry


@contextmanager
def approved_temporal(root):
    sample = Path(__file__).resolve().parents[2] / "sample_data/minimal_same_grid_temporal"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request["initialization_policy"] = "fresh"
    request["idempotency_key"] = "temporal-s3-acceptance"
    request["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    reference = request["data_bindings"]["pod.snapshots"]
    reference["uri"] = "s3://test-bucket/data/temporal.npz?versionId=v1"
    content = (sample / "snapshots_minimal.npz").read_bytes()
    reference["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/temporal.npz", content, "v1")
        configuration = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
            "cache_root": str(root / "cache"),
            "approved_sources": [{"artifact": reference, "size_bytes": len(content)}]}
        path = root / "service.json"
        path.write_text(json.dumps(configuration), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, access_key="synthetic", secret_key="synthetic-not-a-secret") as inputs:
            yield request, config, inputs, fixture


def test_prepared_temporal_s3_preflight_has_data_shape_and_no_job(tmp_path):
    with approved_temporal(tmp_path) as (request, _, inputs, _):
        before = snapshot(tmp_path / "cache")
        original = json.loads(json.dumps(request))
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            response = api.post("/production-orders/validate", json=request)
            assert response.status_code == 200, response.text
            report = response.json()
            assert report["valid"] and report["submission_ready"], report
            assert len(report["dataset_validations"]) == 1
            assert {item["binding_name"] for item in report["shape_validation"]["dataset_evidence"]} == {
                "pod.snapshots"}
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert snapshot(tmp_path / "cache") == before and request == original


def test_temporal_existing_bounded_acceptance_entry(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_temporal(tmp_path) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "acceptance", credentials={
            "access_key": "synthetic", "secret_key": "synthetic-not-a-secret"})
        assert report["status"] == "passed" and report["reopen_idempotency_verified"]
        assert report["component"] == "TemporalFieldChain" and report["submission_ready"]
        assert report["http_transport"] == "in_process_TestClient" and not report["production_approved"]


def test_temporal_network_http_submission_and_strict_retry(tmp_path):
    from tests.service.minio_temporal_acceptance import verify_temporal

    with approved_temporal(tmp_path) as (request, config, _, _):
        report = verify_temporal(config, request, tmp_path / "recovery", credentials={
            "access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}, denied_credentials={
            "access_key": "denied", "secret_key": "synthetic-not-a-secret"})
        assert report["status"] == "passed" and report["source_preserved"]
        assert report["http_transport"] == "preflight_submit_query_retry_real_loopback_serve"
        assert report["retry_epochs"] == [2] and report["fresh_epochs"] == [1]


def test_temporal_s3_one_epoch_delivery_and_reopened_idempotency(tmp_path):
    with approved_temporal(tmp_path) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        cached = snapshot(tmp_path / "cache")
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job_id, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, job_id)
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{order_id}").json()["order"]
            binding = order["s3_input_binding"]
            assert binding["contract"] == "s3-production-input-binding-v1"
            assert binding["source"] == request["data_bindings"]["pod.snapshots"]
            assert binding["local"] == order["data_bindings"]["pod.snapshots"]
            epochs = [item["epoch"] for item in api.get(f"/jobs/{job_id}/events").json()
                      if item["event"] == "epoch"]
            assert epochs == [1]
            model = api.get(f"/jobs/{job_id}/model")
            assert model.status_code == 200, model.text
            onnx.checker.check_model(model.content)
            delivered = snapshot(jobs / job_id)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
            assert replay.json()["job_id"] == job_id
            assert api.get(f"/production-orders/{order_id}").json()["order"] == order
            assert len(api.get("/jobs").json()["jobs"]) == 1
        assert snapshot(jobs / job_id) == delivered
        assert snapshot(tmp_path / "cache") == cached and request == original


@pytest.mark.parametrize("fault", ["unapproved_version", "contract", "parquet", "extra_binding", "missing_binding",
    "mixed_local", "edge", "duplicate_node", "training_control", "initialization_source", "runtime_policy",
    "candidate", "epochs", "batch_size", "permission", "payload", "custom", "pinn", "hpo", "device", "delivery"])
def test_temporal_s3_unqualified_request_never_creates_order_or_run(tmp_path, fault):
    with approved_temporal(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["pod.snapshots"]
        network = request["recipe_snapshot"]["nodes"][1]["parameters"]
        if fault == "unapproved_version":
            ref["version"] += "-unapproved"
        elif fault == "contract":
            ref["metadata"]["contract_id"] = "unqualified-contract"
        elif fault == "parquet":
            ref["format"] = "parquet"
        elif fault == "extra_binding":
            request["data_bindings"]["network.coefficients"] = json.loads(json.dumps(ref))
        elif fault == "missing_binding":
            request["data_bindings"].clear()
        elif fault == "mixed_local":
            local = json.loads(json.dumps(ref))
            local["uri"] = next((tmp_path / "cache").rglob("payload.npz")).resolve().as_uri()
            request["data_bindings"]["network.coefficients"] = local
        elif fault == "edge":
            request["recipe_snapshot"]["edges"].pop()
        elif fault == "duplicate_node":
            request["recipe_snapshot"]["nodes"].append(json.loads(json.dumps(request["recipe_snapshot"]["nodes"][1])))
        elif fault == "training_control":
            request["training_control"] = {}
        elif fault == "initialization_source":
            request["initialization_source"] = {}
        elif fault == "runtime_policy":
            request["initialization_policy"] = "runtime_policy"
        elif fault == "candidate":
            network["incremental"] = {"mode": "finetune"}
        elif fault == "epochs":
            network["epochs"] = 257
        elif fault == "batch_size":
            network["batch_size"] = 1025
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault in {"custom", "pinn", "hpo"}:
            network[{"custom": "component_definition"}.get(fault, fault)] = {}
        elif fault == "device":
            request["device"] = "cuda"
        elif fault == "delivery":
            request["requested_delivery_format"] = "bundle"
        else:
            next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"synthetic damaged source")
        retained = snapshot(tmp_path / "cache")
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 422 or (preflight.status_code == 200
                                                   and not preflight.json()["submission_ready"]), preflight.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (409, 422), response.text
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert snapshot(tmp_path / "cache") == retained


@pytest.mark.parametrize("fault", ["valid", "permission", "payload", "disabled", "stop-proof", "checkpoint", "missing-checkpoint"])
def test_temporal_s3_recorded_epoch_failure_retries_only_remaining_epoch(tmp_path, fault):
    with approved_temporal(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(api, source)
            assert failed["status"] == "failed", failed
        pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1
        checkpoint = pointer.parent / manifest["checkpoint_file"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"damaged synthetic data")
        elif fault == "stop-proof":
            # Remove authority only from this new synthetic fixture; never forge it.
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                row = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source,)).fetchone()
                run = json.loads(row[0])
                run.pop("ordinary_launch_authority", None)
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), source))
        elif fault == "checkpoint":
            checkpoint.write_bytes(b"damaged synthetic checkpoint")
        elif fault == "missing-checkpoint":
            checkpoint.rename(checkpoint.with_suffix(".retained-missing"))
        retained, cached = snapshot(jobs / source), snapshot(tmp_path / "cache")
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=None if fault == "disabled" else inputs)) as api:
            body = {"idempotency_key": "temporal-s3-strict-retry"}
            response = api.post(f"/jobs/{source}/retry", json=body)
            if fault != "valid":
                if response.status_code == 202:
                    assert fault in {"checkpoint", "missing-checkpoint"}, response.text
                    rejected = response.json()["job_id"]
                    result = terminal(api, rejected)
                    assert result["status"] == "failed", result
                    assert not [event for event in api.get(f"/jobs/{rejected}/events").json()
                                if event["event"] == "epoch"]
                    assert api.get(f"/jobs/{rejected}/model").status_code != 200
                    assert len(api.get("/jobs").json()["jobs"]) == 2
                else:
                    assert response.status_code in (409, 422), response.text
                    assert len(api.get("/jobs").json()["jobs"]) == 1
                assert len(api.get("/production-orders").json()["orders"]) == 1
                assert snapshot(jobs / source) == retained and snapshot(tmp_path / "cache") == cached
                return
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
            pod = next(stage for stage in stages if stage["node_id"] == "pod")
            assert pod["cache_validation"]["status"] == "hit", pod
            assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
            assert len(api.get("/jobs").json()["jobs"]) == 2
            assert len(api.get("/production-orders").json()["orders"]) == 1
        assert snapshot(jobs / source) == retained and snapshot(tmp_path / "cache") == cached
