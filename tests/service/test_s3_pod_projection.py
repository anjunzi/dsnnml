"""Pinned three-object POD projection through existing production HTTP APIs."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from examples.pod_projection_preflight.prepare_request import build_request
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal

CREDENTIALS = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}


@contextmanager
def approved_projection(root, *, wrong_identity=False):
    build_request(root / "data")
    request = json.loads((root / "data" / "production-order.json").read_text("utf-8"))
    request.update(initialization_policy="runtime_policy", idempotency_key="s3-projection-synthetic")
    if wrong_identity:
        request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"] = "0" * 64
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        approved = []
        for name, ref in request["data_bindings"].items():
            content = ArtifactRef.from_value(ref).local_path().read_bytes()
            key = "data/" + name.split(".")[1] + ".npz"
            fixture.seed(key, content, "v1")
            ref["uri"] = "s3://test-bucket/" + key + "?versionId=v1"
            approved.append({"artifact": ref, "size_bytes": len(content)})
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"), "approved_sources": approved}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


def test_projection_three_sources_preflight_bundle_and_reopen(tmp_path):
    with approved_projection(tmp_path) as (request, _, inputs, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job_id, order_id = response.json()["job_id"], response.json()["order_id"]
            result = terminal(api, job_id)
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{order_id}").json()["order"]
            evidence = order["s3_input_binding"]
            assert evidence["contract"] == "s3-production-input-bindings-v3"
            assert len(evidence["bindings"]) == 3
            for entry in evidence["bindings"]:
                assert entry["source"] == request["data_bindings"][entry["binding_name"]]
                assert entry["local"] == order["data_bindings"][entry["binding_name"]]
            card = api.get(f"/jobs/{job_id}/card").json()
            assert card["training"] == {"mode": "source_operator_projection", "training_performed": False}
            bundle = api.get(f"/jobs/{job_id}/bundle")
            assert bundle.status_code == 200
            assert hashlib.sha256(bundle.content).hexdigest() == request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"]
            assert api.post(f"/jobs/{job_id}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "not-training"}).status_code == 422
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
            assert replay.json()["job_id"] == job_id
            assert api.get(f"/production-orders/{order_id}").json()["order"] == order


@pytest.mark.parametrize("role", ["source", "basis", "trajectory"])
@pytest.mark.parametrize("fault", ["version", "permission", "cache"])
def test_projection_each_fixed_source_is_required(tmp_path, role, fault):
    with approved_projection(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["pod." + role]
        if fault == "version":
            ref["version"] += "-unapproved"
        elif fault == "permission":
            fixture.deny_prefix = "data/" + role + ".npz"
        else:
            for mapping in (tmp_path / "cache").rglob("mapping.json"):
                value = json.loads(mapping.read_text("utf-8"))
                if value["source"]["artifact_id"] == ref["artifact_id"]:
                    (mapping.parent / "payload.npz").write_bytes(b"owned synthetic damaged input")
        before = {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"]
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert api.get("/jobs").json()["jobs"] == []
        assert before == {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["fresh", "onnx", "missing", "mixed", "units", "identity", "parameters"])
def test_projection_modes_and_cross_input_contract_not_relaxed(tmp_path, fault):
    with approved_projection(tmp_path) as (request, _, inputs, _):
        if fault == "fresh":
            request["initialization_policy"] = "fresh"
        elif fault == "onnx":
            request["requested_delivery_format"] = "onnx"
        elif fault == "missing":
            request["data_bindings"].pop("pod.basis")
        elif fault == "mixed":
            request["data_bindings"]["pod.basis"]["uri"] = (tmp_path / "data/basis.npz").as_uri()
        elif fault == "units":
            request["data_bindings"]["pod.basis"]["metadata"]["states"][0]["unit"] = "C"
        elif fault == "identity":
            request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"] = "0" * 64
        else:
            request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            assert api.get("/jobs").json()["jobs"] == []


def test_projection_retry_reuses_owned_stage_without_rebuilding(tmp_path, monkeypatch):
    with approved_projection(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "s3_projection_complete_stage" in preview.json()["checked"]
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "projection-owned-stage"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded", result
        stage = api.get(f"/jobs/{target}/stages").json()[0]
        assert stage["cache_origin"]["source_job_id"] == source
        assert stage["cache_validation"]["reason"] == "s3_projection_direct_stage_verified_no_rebuild"
        assert not (tmp_path / "jobs" / target / "pod_projection").exists()
        assert hashlib.sha256(api.get(f"/jobs/{target}/bundle").content).hexdigest() == request["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"]
        card = api.get(f"/jobs/{target}/card").json()
        assert card["job_id"] == target and card["training"]["training_performed"] is False
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "jobs" / source).rglob("*") if p.is_file()}


def test_bounded_projection_tool_never_uses_epochs_or_fresh(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_projection(tmp_path) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "acceptance", credentials=CREDENTIALS)
        assert report["status"] == "passed" and report["training_performed"] is False
        assert "training_epochs" not in report and report["retry_qualified"] is False


def test_approved_storage_identity_is_not_projection_qualification(tmp_path):
    with approved_projection(tmp_path, wrong_identity=True) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200 and not preview.json()["submission_ready"]
        assert preview.json()["pod_numerical_validation"]["status"] == "failed"
        assert api.get("/jobs").json()["jobs"] == []
        response = api.post("/production-orders", json=request)
        assert response.status_code in (202, 422), response.text
        if response.status_code == 202:
            job = response.json()["job_id"]
            assert terminal(api, job)["status"] == "failed"
            assert api.get(f"/jobs/{job}/bundle").status_code == 409
