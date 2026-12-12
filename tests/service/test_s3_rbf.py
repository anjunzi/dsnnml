"""RBF immutable input and strict complete-stage recovery at existing HTTP seams."""

import hashlib
import json
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf_stage import snapshot

ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


def test_maintainer_rbf_acceptance_uses_bounded_existing_sample_without_epochs():
    from scripts.s3_production_acceptance import bounded_sample

    request, data, binding = bounded_sample("RBFLifter")
    assert binding == "lifter.interpolation_data" and data.is_file()
    assert request["recipe_snapshot"]["nodes"][0]["parameters"] == {"c": .3, "ridge": 1e-6, "field_variables": []}
    assert request["data_bindings"][binding]["metadata"]["contract_id"] == "rbf-interpolation-v1"


@contextmanager
def approved_rbf(root, *, content=None):
    sample = ROOT / "sample_data/minimal_rbf_reconstruction"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request.update(initialization_policy="fresh", idempotency_key="synthetic-rbf-s3")
    request["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = .3
    ref = request["data_bindings"]["lifter.interpolation_data"]
    ref["uri"] = "s3://test-bucket/data/rbf.npz?versionId=v1"
    ref["metadata"]["contract_id"] = "rbf-interpolation-v1"
    content = (sample / "rbf_reconstruction_minimal.npz").read_bytes() if content is None else content
    ref["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(root) as fixture, connect(fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/rbf.npz", content, "v1")
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"), "approved_sources": [{"artifact": ref, "size_bytes": len(content)}]}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, inputs, fixture


def fail_final_card(api, request, monkeypatch, *, source=None):
    original = Path.write_text

    def write(path, *args, **kwargs):
        # Parent finalization only; child execution writes its own immutable
        # base card, model, report and succeeded stage before this boundary.
        if path.name == "card.json" and (path.parent / "stages").is_dir():
            raise OSError("synthetic RBF final card failure")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", write)
        response = api.post(f"/jobs/{source}/retry" if source else "/production-orders",
                            json={"idempotency_key": "rbf-middle"} if source else request)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "failed" and "synthetic RBF final card failure" in result["error"], result
    assert api.get(f"/jobs/{job}/stages").json()[0]["status"] == "succeeded"
    return job


def test_rbf_s3_failed_delivery_recovers_original_model_without_refit(tmp_path, monkeypatch):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        source = fail_final_card(api, request, monkeypatch)
        stage = api.get(f"/jobs/{source}/stages").json()[0]
        before = snapshot(tmp_path / "jobs" / source)
        body = {"idempotency_key": "rbf-restore"}
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "s3_rbf_ancestor_stages" in preview.json()["checked"]
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["recovery_mode"] == "completed_stage_only"
        restored = api.get(f"/jobs/{target}/stages").json()[0]
        assert restored["cache_validation"]["status"] == "hit"
        assert restored["cache_origin"]["source_job_id"] == source
        for name in ("model", "checkpoint", "report"):
            assert Path(restored["artifacts"][name]).read_bytes() == Path(stage["artifacts"][name]).read_bytes()
        assert restored["output_artifacts"]["dense_field"]["artifact_id"] == stage["output_artifacts"]["dense_field"]["artifact_id"]
        assert api.get(f"/jobs/{target}/model").status_code == 200
        assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
        assert snapshot(tmp_path / "jobs" / source) == before


@pytest.mark.parametrize("fault", ["contract", "parameters", "runtime_policy", "format", "metadata", "version", "port"])
def test_unqualified_rbf_inputs_do_not_create_orders(tmp_path, fault):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        ref = request["data_bindings"]["lifter.interpolation_data"]
        if fault == "contract":
            ref["metadata"].pop("contract_id")
        elif fault == "parameters":
            request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
        elif fault == "runtime_policy":
            request["initialization_policy"] = "runtime_policy"
        elif fault == "format":
            ref["format"] = "parquet"
        elif fault == "metadata":
            ref["metadata"]["unreviewed"] = True
        elif fault == "version":
            ref["version"] = "unapproved"
        else:
            request["data_bindings"]["lifter.training_data"] = request["data_bindings"].pop("lifter.interpolation_data")
        before = snapshot(tmp_path / "cache")
        response = api.post("/production-orders/validate", json=request)
        assert response.status_code == 200 and not response.json()["submission_ready"]
        assert api.post("/production-orders", json=request).status_code == 422
        assert api.get("/jobs").json()["jobs"] == []
        assert snapshot(tmp_path / "cache") == before


def test_approved_bytes_are_not_a_valid_npz_contract_by_themselves(tmp_path):
    with approved_rbf(tmp_path, content=b"synthetic invalid archive") as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200 and not preview.json()["submission_ready"]
        response = api.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert api.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("fault", ["missing_stage", "checkpoint", "permission", "stop", "high_condition"])
def test_rbf_bad_source_cannot_silently_refit_or_create_retry(tmp_path, monkeypatch, fault):
    from tests.service.test_restart_stop_fence_api import _storage_fault

    with approved_rbf(tmp_path) as (request, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        if fault == "high_condition":
            request["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = None
        source = fail_final_card(api, request, monkeypatch)
        stage = api.get(f"/jobs/{source}/stages").json()[0]
        if fault == "missing_stage":
            next((tmp_path / "jobs" / source / "stages").glob("*.json")).unlink()
        elif fault == "checkpoint":
            Path(stage["artifacts"]["checkpoint"]).write_bytes(b"synthetic corrupted checkpoint")
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "stop":
            _storage_fault(tmp_path / "jobs", source, lambda run: run.pop("ordinary_launch_authority"))
        before = snapshot(tmp_path / "jobs" / source)
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rbf-invalid"})
        assert response.status_code == 409, response.text
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert snapshot(tmp_path / "jobs" / source) == before


@pytest.mark.parametrize("fault", ["valid", "ancestor_stage", "direct_missing"])
def test_rbf_repeated_delivery_failure_requires_each_generations_evidence(tmp_path, monkeypatch, fault):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        middle = fail_final_card(api, request, monkeypatch, source=source)
        if fault == "ancestor_stage":
            stage = api.get(f"/jobs/{source}/stages").json()[0]
            Path(stage["artifacts"]["model"]).write_bytes(b"synthetic changed root model")
        elif fault == "direct_missing":
            next((tmp_path / "jobs" / middle / "stages").glob("*.json")).unlink()
        before = {job: snapshot(tmp_path / "jobs" / job) for job in (source, middle)}
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "rbf-third"})
        if fault == "valid":
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded" and result["attempt"] == 3, result
            assert result["root_job_id"] == source
            restored = api.get(f"/jobs/{target}/stages").json()[0]
            assert restored["output_artifacts"]["dense_field"]["artifact_id"] == f"{source}:lifter:dense_field"
            authority = api.app.state.manager._orders.get_run(target)["ordinary_launch_authority"]
            assert authority["processes"] == {} and authority["returned"] is True
        else:
            assert response.status_code == 409 and len(api.get("/jobs").json()["jobs"]) == 2, response.text
        assert all(snapshot(tmp_path / "jobs" / job) == saved for job, saved in before.items())


@pytest.mark.parametrize("fault", ["manifest", "permission", "stop"])
def test_rbf_queued_retry_rechecks_before_stage_import(tmp_path, monkeypatch, fault):
    from tests.service.test_restart_stop_fence_api import _storage_fault

    with approved_rbf(tmp_path) as (request, inputs, fixture), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        pending = []

        def hold(fn, *args, **kwargs):
            pending.append((fn, args, kwargs))
            return Future()

        with monkeypatch.context() as patch:
            patch.setattr(api.app.state.manager._pool, "submit", hold)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rbf-queued"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            if fault == "manifest":
                path = next((tmp_path / "jobs" / source / "stages").glob("*.json"))
                path.write_bytes(path.read_bytes() + b" ")
            elif fault == "permission":
                fixture.deny_prefix = "data/"
            else:
                _storage_fault(tmp_path / "jobs", source, lambda run: run.pop("ordinary_launch_authority"))
        before = snapshot(tmp_path / "jobs" / source)
        assert len(pending) == 1
        fn, args, kwargs = pending.pop()
        fn(*args, **kwargs)
        assert terminal(api, target)["status"] == "failed"
        assert api.get(f"/jobs/{target}/model").status_code == 409
        assert not list((tmp_path / "jobs" / target).rglob("*.onnx"))
        assert snapshot(tmp_path / "jobs" / source) == before


def test_rbf_explicit_fresh_retrain_is_a_new_fitted_identity(tmp_path):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        response = api.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert terminal(api, source)["status"] == "succeeded"
        before = snapshot(tmp_path / "jobs" / source)
        body = {"idempotency_key": "rbf-explicit-fresh", "initialization_policy": "fresh"}
        response = api.post(f"/jobs/{source}/retrain", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded" and not result.get("source_job_id"), result
        stage = api.get(f"/jobs/{target}/stages").json()[0]
        assert stage["output_artifacts"]["dense_field"]["artifact_id"] == f"{target}:lifter:dense_field"
        assert api.post(f"/jobs/{source}/retrain", json=body).json()["job_id"] == target
        assert snapshot(tmp_path / "jobs" / source) == before
