"""Preset SAC S3 environment inputs; simulation only, never live equipment."""

import hashlib
import io
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import jsonschema
import onnx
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
from tests.service.test_s3_retry import _registry

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_sac(root, *, invalid_data=None):
    sample = ROOT / "sample_data/minimal_sac_simulation"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request.update(initialization_policy="fresh", idempotency_key="s3-sac-synthetic")
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(episodes=1, horizon=4, batch_size=2)
    artifact = request["data_bindings"]["model.environment"]
    artifact["uri"] = "s3://test-bucket/data/environment.npz?versionId=v1"
    content = (sample / "data.npz").read_bytes()
    if invalid_data:
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        if invalid_data == "nan":
            arrays["A"][0, 0] = np.nan
        elif invalid_data == "unstable":
            arrays["A"] = np.eye(arrays["A"].shape[0], dtype=np.float32)
        elif invalid_data == "overlap":
            arrays["test_initial_states"][0] = arrays["train_initial_states"][0]
        elif invalid_data == "dimensions":
            arrays["B"] = arrays["B"][:-1]
        else:
            raise ValueError("unknown synthetic environment fault")
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        content = buffer.getvalue()
        artifact["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/environment.npz", content, "v1")
        raw = json.loads(json.dumps({"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
            "cache_root": str(root / "cache"), "approved_sources": [{"artifact": artifact, "size_bytes": len(content)}]}))
        schema = json.loads((ROOT / "contracts/s3-production-service.schema.json").read_text("utf-8"))
        jsonschema.Draft202012Validator(schema).validate(raw)
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_sac_s3_environment_preflight_train_fresh_and_reopen(tmp_path):
    with approved_sac(tmp_path) as (request, _, inputs, _):
        original = json.loads(json.dumps(request))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and report.json()["submission_ready"], report.text
            assert report.json()["dataset_validations"][0]["contract_id"] == "offline-control-v1"
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            assert result["summary"]["resumed_from_episode"] == 0
            assert result["summary"]["delivery_type"] == "offline_simulation_policy"
            order = api.get(f"/production-orders/{order_id}").json()["order"]
            assert order["s3_input_binding"]["source"] == request["data_bindings"]["model.environment"]
            model = api.get(f"/jobs/{job}/model")
            assert model.status_code == 200
            onnx.checker.check_model(model.content)
            response = api.post(f"/jobs/{job}/retrain", json={"idempotency_key": "sac-s3-fresh", "initialization_policy": "fresh"})
            assert response.status_code == 202, response.text
            fresh = terminal(api, response.json()["job_id"])
            assert fresh["status"] == "succeeded" and not fresh.get("source_job_id"), fresh
            assert fresh["summary"]["resumed_from_episode"] == 0
            fresh_order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            assert fresh_order["s3_input_binding"] == order["s3_input_binding"]
            assert fresh_order["configuration_source"]["job_id"] == job
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["job_id"] == job and replay.json()["idempotent_replay"]
        assert request == original


def test_sac_bounded_acceptance_reports_episodes_not_epochs(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_sac(tmp_path) as (request, config, _, _):
        result = verify_production_input(config, request, tmp_path / "evidence", credentials=CREDENTIALS)
        assert result["status"] == "passed" and result["reopen_idempotency_verified"]
        assert result["component"] == "SACAgent" and result["training_episodes"] == 1
        assert "training_epochs" not in result


def test_sac_valid_saved_structure_remains_outside_s3_qualification(tmp_path):
    from tests.models.test_sac_designed import definition

    with approved_sac(tmp_path) as (request, _, inputs, _):
        parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
        parameters.pop("hidden")
        parameters["component_definition"] = definition([4, 3], [5])
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            assert any(item["code"] == "S3_INPUT_NOT_READY" for item in report.json()["error_items"]), report.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("fault", ["valid", "checkpoint", "missing", "foreign", "nan", "optimizer", "permission"])
def test_sac_s3_retry_requires_owned_episode_state(tmp_path, fault):
    with approved_sac(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["episodes"] = 2
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(_registry))
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed", result
        pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1  # The generic envelope stores SAC's completed episode.
        if fault == "checkpoint":
            (pointer.parent / manifest["checkpoint_file"]).write_bytes(b"damaged synthetic SAC checkpoint")
        elif fault == "missing":
            pointer.unlink()  # New synthetic test artifact only.
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault in {"foreign", "nan", "optimizer"}:
            from dsnnml.training.resume_checkpoint import RunCheckpointStore

            store = RunCheckpointStore(pointer.parent, component=manifest["component"], node_id=manifest["node_id"],
                execution_fingerprint=manifest["execution_fingerprint"], run_id=source)
            payload, status = store.load(pointer.parent)
            assert status == "restored" and payload["sac_state"]["completed_episode"] == 1
            state = payload["sac_state"]
            if fault == "foreign":
                state["context"]["training_id"] = "foreign-order"
            elif fault == "nan":
                next(iter(state["networks"]["actor"].values())).view(-1)[0] = float("nan")
            else:
                optimizer = next(iter(state["optimizers"].values()))
                next(iter(optimizer["state"].values()))["exp_avg"].fill_(float("nan"))
            store.save(payload, completed_epoch=1)
        preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / source).rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "sac-s3-retry"})
            if fault == "permission":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                episodes = [e["episode"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                if fault == "valid":
                    assert result["status"] == "succeeded", result
                    assert result["summary"]["resumed_from_episode"] == 1
                    assert result["summary"]["resume_source_job_id"] == source
                    assert episodes == [2]
                else:
                    assert result["status"] == "failed", result
                    assert episodes == []
                    assert api.get(f"/jobs/{target}/model").status_code != 200
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / source).rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["permission", "payload", "version", "metadata", "port", "format", "custom", "candidate", "search"])
def test_sac_s3_unapproved_source_or_mode_does_not_create_run(tmp_path, fault):
    with approved_sac(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["model.environment"]
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "payload":
            next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"damaged synthetic input")
        elif fault == "version":
            ref["uri"] = ref["uri"].replace("v1", "v2")
        elif fault == "metadata":
            ref["metadata"]["unreviewed"] = True
        elif fault == "port":
            request["data_bindings"]["model.training_data"] = request["data_bindings"].pop("model.environment")
        elif fault == "format":
            ref["format"] = "parquet"
        else:
            request["recipe_snapshot"]["nodes"][0]["parameters"][
                {"custom": "component_definition", "candidate": "incremental", "search": "hpo"}[fault]] = {}
        preserved = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == preserved


@pytest.mark.parametrize("fault", ["nan", "unstable", "overlap", "dimensions"])
def test_sac_s3_approved_object_still_requires_valid_simulation(tmp_path, fault):
    with approved_sac(tmp_path, invalid_data=fault) as (request, _, inputs, _):
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            report = api.post("/production-orders/validate", json=request)
            assert report.status_code == 200 and not report.json()["valid"], report.text
            response = api.post("/production-orders", json=request)
            assert response.status_code in (202, 422), response.text
            if response.status_code == 202:
                job = response.json()["job_id"]
                result = terminal(api, job)
                assert result["status"] == "failed", result
                assert not [e for e in api.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"]
                assert api.get(f"/jobs/{job}/model").status_code != 200
