"""Explicit no-fit HTTP numerical inspection, using the real minimal example."""

import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.app import create_app
from examples.pod_identification_preflight.prepare_request import build_request


def assert_no_registration(client, jobs):
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    assert not (jobs / ".pod-identifications").exists()


def test_real_generated_request_http_and_discovery_without_fit_or_registration(tmp_path, monkeypatch):
    data, jobs = tmp_path / "data", tmp_path / "jobs"
    request = build_request(data)
    assert json.loads((data / "request.json").read_text(encoding="utf-8")) == request
    before = {p.name: p.read_bytes() for p in data.iterdir()}

    def forbidden(*args, **kwargs):
        pytest.fail("HTTP inspection must not dispatch or perform parent-side numerics")

    with TestClient(create_app(jobs_dir=jobs, runner=forbidden)) as client:
        monkeypatch.setattr(np.linalg, "svd", forbidden)
        monkeypatch.setattr(np.linalg, "lstsq", forbidden)
        response = client.post("/pod-identifications/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["design"]["design_rank"] == report["design"]["design_width"] == 3
        assert report["design"]["transition_count"] == 3
        assert report["design"]["numerical_prerequisites_verified"]
        assert report["cross_file_consistency_verified"] and report["estimated_work"] == 77
        assert not report["training_performed"] and not report["full_execution_verified"]
        assert not report["physical_provenance_verified"]
        assert "artifact" not in report and "job_id" not in report
        assert report == client.post("/pod-identifications/validate", json=request).json()
        capability = client.get("/pod-identifications/contracts").json()["numerical_prerequisite_validation"]
        assert capability["supported"] and capability["path"] == "/pod-identifications/validate"
        assert not capability["full_execution_verified"]
        spec = client.get("/openapi.json").json()
        operation = spec["paths"]["/pod-identifications/validate"]["post"]
        assert {"200", "422", "503", "504"} <= set(operation["responses"])
        for name in ("IdentificationInspectionReport", "IdentificationDesignInspection", "IdentificationInspectionSource"):
            assert all(field.get("description") for field in spec["components"]["schemas"][name]["properties"].values())
        assert_no_registration(client, jobs)
    assert before == {p.name: p.read_bytes() for p in data.iterdir()}


@pytest.mark.parametrize("fault", ["rank", "basis", "group", "checksum"])
def test_real_invalid_inputs_are_sanitized_and_do_not_register(tmp_path, fault):
    request = build_request(tmp_path / "data")
    if fault == "group":
        request["evaluation"][0]["metadata"]["group_id"] = request["training"][0]["metadata"]["group_id"]
    elif fault == "checksum":
        request["basis"]["checksum"] = "sha256:" + "0" * 64
    else:
        ref = request["basis"] if fault == "basis" else request["training"][0]
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        if fault == "basis":
            arrays["basis"] *= 2
        else:
            arrays["controls"][:] = 1
        np.savez(path, **arrays)
        replacement = ArtifactRef.from_local_file(ref["artifact_id"], path, kind="dataset", format="npz",
            version=ref["version"], metadata=ref["metadata"]).to_dict()
        ref.update(replacement)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-identifications/validate", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "POD_IDENTIFICATION_INSPECTION_INVALID"
        assert str(tmp_path) not in response.text
        assert_no_registration(client, jobs)


@pytest.mark.parametrize("fault", ["extra", "boolean_period", "string_period", "unknown_contract"])
def test_invalid_wrapper_never_spawns(tmp_path, monkeypatch, fault):
    request = build_request(tmp_path / "data")
    if fault == "extra":
        request["numerical_prerequisites_verified"] = True
    elif fault == "boolean_period":
        request["sample_period_seconds"] = True
    elif fault == "string_period":
        request["sample_period_seconds"] = "0.25"
    else:
        request["basis"]["metadata"]["contract_id"] = "unknown"
    monkeypatch.setattr("dsnnml.service.pod_identification_api.inspect_identification_isolated",
        lambda **kwargs: pytest.fail("invalid request must not spawn"))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-identifications/validate", json=request)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert_no_registration(client, jobs)


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504), ("INVALID", 422)])
def test_worker_failures_are_explicit_http_errors_not_success(tmp_path, monkeypatch, code, status):
    request = build_request(tmp_path / "data")

    def fail(**kwargs):
        raise worker.ProjectionEvaluationError("POD_IDENTIFICATION_INSPECTION_" + code, "测试故障")

    monkeypatch.setattr("dsnnml.service.pod_identification_api.inspect_identification_isolated", fail)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-identifications/validate", json=request)
        assert response.status_code == status
        assert response.json()["error"]["code"] == "POD_IDENTIFICATION_INSPECTION_" + code
        assert response.json()["error"]["retryable"] is (code == "BUSY")
        assert_no_registration(client, jobs)


def test_real_shared_busy_slot_does_not_spawn(tmp_path, monkeypatch):
    request = build_request(tmp_path / "data")
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("no queue"))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert worker._SLOT.acquire(blocking=False)
        try:
            assert client.post("/pod-identifications/validate", json=request).status_code == 503
        finally:
            worker._SLOT.release()
        assert_no_registration(client, jobs)


def test_generated_directory_never_overwritten(tmp_path):
    root = tmp_path / "data"
    request = build_request(root)
    original = copy.deepcopy(request)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(FileExistsError):
        build_request(root)
    assert request == original and before == {p.name: p.read_bytes() for p in root.iterdir()}
