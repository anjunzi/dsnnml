"""Public real CPU identity inspection, not registration or trajectory evaluation."""

import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.app import create_app
from examples.pod_projection_preflight.prepare_request import build_request


def no_side_effects(client, jobs):
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    assert not (jobs / ".pod-projections").exists()


def test_real_sample_http_repeat_schema_discovery_and_no_parent_numeric_work(tmp_path, monkeypatch):
    directory, jobs = tmp_path / "data", tmp_path / "jobs"
    request = build_request(directory)
    assert json.loads((directory / "request.json").read_text(encoding="utf-8")) == request
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert set(before) == {"source.npz", "basis.npz", "trajectory.npz", "request.json", "production-order.json"}
    def forbidden(*args, **kwargs):
        pytest.fail("inspection must not register, dispatch, or compute parent projection")
    with TestClient(create_app(jobs_dir=jobs, runner=forbidden)) as client:
        monkeypatch.setattr("dsnnml.service.pod_projection_api._store", forbidden)
        monkeypatch.setattr("dsnnml.models.reduction.pod_projection.expm", forbidden)
        monkeypatch.setattr(np.linalg, "lstsq", forbidden)
        response = client.post("/pod-projections/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["artifact_sha256"] == request["trajectory"]["metadata"]["projection_sha256"]
        assert report["dimensions"] == dict(states=2, pod_modes=1, inputs=1, outputs=1, steps=3)
        assert report["projection_artifact_identity_verified"] and report["numerical_prerequisites_verified"]
        for key in ("training_performed", "rollout_performed", "full_execution_verified", "physical_provenance_verified"):
            assert report[key] is False
        for role in ("source", "basis", "trajectory"):
            assert report[role] == {key: request[role][key] for key in ("artifact_id", "version", "checksum", "metadata")}
        assert report == client.post("/pod-projections/validate", json=request).json()
        assert not {"artifact", "job_id", "run_id", "metrics"}.intersection(report)
        capability = client.get("/pod-projections/contracts").json()["projection_identity_validation"]
        assert capability["supported"] and capability["path"] == "/pod-projections/validate"
        assert not capability["full_execution_verified"] and not capability["registration_performed"]
        spec = client.get("/openapi.json").json()
        assert {"200", "422", "503", "504"} <= set(spec["paths"]["/pod-projections/validate"]["post"]["responses"])
        for name in ("ProjectionInspectionRequest", "ProjectionInspectionReport",
                     "ProjectionInspectionDimensions", "ProjectionInspectionSource"):
            assert all(field.get("description") for field in spec["components"]["schemas"][name]["properties"].values())
        no_side_effects(client, jobs)
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("fault", ["digest", "source_version", "basis_version", "checksum", "basis", "time"])
def test_real_invalid_input_rejected_without_path_leak_or_partial_report(tmp_path, fault):
    request = build_request(tmp_path / "data")
    if fault == "digest":
        request["trajectory"]["metadata"]["projection_sha256"] = "0" * 64
    elif fault.endswith("version"):
        request[fault.split("_")[0]]["version"] = "new-version"
    elif fault == "checksum":
        request["source"]["checksum"] = "sha256:" + "0" * 64
    else:
        ref = request["basis"] if fault == "basis" else request["trajectory"]
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays["basis" if fault == "basis" else "times_seconds"] *= 2
        np.savez(path, **arrays)
        ref.update(ArtifactRef.from_local_file(ref["artifact_id"], path, kind="dataset", format="npz",
            version=ref["version"], metadata=ref["metadata"]).to_dict())
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-projections/validate", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "POD_PROJECTION_INSPECTION_INVALID"
        assert str(tmp_path) not in response.text and "artifact_sha256" not in response.json()
        no_side_effects(client, jobs)


@pytest.mark.parametrize("fault", ["extra", "boolean_period", "string_period", "missing_trajectory",
                                    "source", "basis", "trajectory"])
def test_invalid_request_never_dispatches_worker(tmp_path, monkeypatch, fault):
    request = build_request(tmp_path / "data")
    if fault == "extra":
        request["projection_artifact_identity_verified"] = True
    elif fault == "boolean_period":
        request["sample_period_seconds"] = True
    elif fault == "string_period":
        request["sample_period_seconds"] = "0.25"
    elif fault == "missing_trajectory":
        del request["trajectory"]
    else:
        request[fault]["metadata"]["contract_id"] = "unknown"
    monkeypatch.setattr("dsnnml.service.pod_projection_api.inspect_projection_isolated",
        lambda **kwargs: pytest.fail("invalid request must not spawn"))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-projections/validate", json=request)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        no_side_effects(client, jobs)


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504), ("INVALID", 422)])
def test_worker_failure_is_explicit_not_success(tmp_path, monkeypatch, code, status):
    request = build_request(tmp_path / "data")
    def fail(**kwargs):
        raise worker.ProjectionEvaluationError("POD_PROJECTION_INSPECTION_" + code, "测试故障")
    monkeypatch.setattr("dsnnml.service.pod_projection_api.inspect_projection_isolated", fail)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-projections/validate", json=request)
        assert response.status_code == status
        assert response.json()["error"]["code"] == "POD_PROJECTION_INSPECTION_" + code
        assert response.json()["error"]["retryable"] is (code == "BUSY")
        no_side_effects(client, jobs)


def test_real_shared_slot_busy_does_not_spawn_or_queue(tmp_path, monkeypatch):
    request = build_request(tmp_path / "data")
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("busy must not spawn"))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert worker._SLOT.acquire(blocking=False)
        try:
            assert client.post("/pod-projections/validate", json=request).status_code == 503
        finally:
            worker._SLOT.release()
        no_side_effects(client, jobs)


def test_sample_destination_must_be_new(tmp_path):
    root = tmp_path / "data"
    request = build_request(root)
    original = copy.deepcopy(request)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(FileExistsError):
        build_request(root)
    assert request == original and before == {p.name: p.read_bytes() for p in root.iterdir()}
