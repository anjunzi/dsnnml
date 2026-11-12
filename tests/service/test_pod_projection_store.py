"""Atomic registration and public construction-to-evaluation CPU flow."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import pod_projection_store as storage
from dsnnml.service.app import create_app
from dsnnml.service.pod_projection_build import build_pod_projection
from tests.service.test_pod_projection_build import sources
from tests.service.test_pod_projection_execution import inputs


def test_real_http_build_lookup_download_and_evaluate_after_restart(tmp_path):
    source, basis = sources(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/pod-projections", json={"source": source, "basis": basis, "sample_period_seconds": .25})
        assert response.status_code == 201, response.text
        record = response.json()
        assert record["provenance"]["source"]["checksum"] == source["checksum"]
        assert client.get("/jobs").json()["jobs"] == []
    identifier = record["artifact"]["artifact_id"]
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get("/pod-projections/" + identifier).json() == record
        download = client.get("/pod-projections/" + identifier + "/model")
        assert download.status_code == 200
        assert "sha256:" + hashlib.sha256(download.content).hexdigest() == record["artifact"]["checksum"]
        _, trajectory = inputs(tmp_path)
        trajectory["metadata"]["projection_sha256"] = record["artifact"]["checksum"][7:]
        result = client.post("/pod-projections/evaluate", json={"projection": record["artifact"], "trajectory": trajectory})
        assert result.status_code == 200, result.text
        assert result.json()["metrics"]["output_error"]["max_abs_per_coordinate"][0] < 1e-12
        assert client.get("/jobs").json()["jobs"] == []


def test_failed_publish_leaves_no_registration(tmp_path, monkeypatch):
    source, basis = sources(tmp_path)
    monkeypatch.setattr(storage, "build_isolated", build_pod_projection)
    root = tmp_path / "store"
    store = storage.PODProjectionStore(root)
    def fail(*args):
        raise OSError("injected rename failure")
    monkeypatch.setattr(storage.os, "rename", fail)
    with pytest.raises(OSError):
        store.create(source, basis, sample_period_seconds=.25)
    assert list(root.iterdir()) == []


@pytest.mark.parametrize("fault", ["package", "record", "missing"])
def test_corrupt_registration_cannot_be_queried_or_downloaded(tmp_path, monkeypatch, fault):
    source, basis = sources(tmp_path)
    monkeypatch.setattr(storage, "build_isolated", build_pod_projection)
    root = tmp_path / "jobs/.pod-projections"
    store = storage.PODProjectionStore(root)
    record = store.create(source, basis, sample_period_seconds=.25)
    identifier = record["artifact"]["artifact_id"]
    directory = root / identifier
    if fault == "package":
        (directory / "projection.zip").write_bytes(b"corrupt")
    elif fault == "record":
        path = directory / "record.json"
        raw = json.loads(path.read_text())
        raw["provenance"]["sample_period_seconds"] = False
        path.write_text(json.dumps(raw))
    else:
        (directory / "projection.zip").unlink()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for suffix in ("", "/model"):
            response = client.get("/pod-projections/" + identifier + suffix)
            assert response.status_code == (404 if fault == "missing" else 422)
            assert str(tmp_path) not in response.text


@pytest.mark.parametrize("period", [True, "0.25", 0, -1])
def test_build_http_requires_explicit_positive_numeric_period(tmp_path, period):
    source, basis = sources(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/pod-projections", json={"source": source, "basis": basis, "sample_period_seconds": period})
        assert response.status_code == 422
        assert not (tmp_path / "jobs/.pod-projections").exists()
