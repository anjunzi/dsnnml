"""Real tiny CPU HTTP build, restart, download and Chinese schema checks."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError
from tests.service.test_pod_identification_execution import sources


def body(tmp_path):
    basis, training, evaluation = sources(tmp_path)
    return dict(basis=basis, training=training, evaluation=evaluation, sample_period_seconds=.25)


def test_http_build_restart_and_download(tmp_path):
    request = body(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        result = client.post("/pod-identifications", json=request)
        assert result.status_code == 201, result.text
        registered = result.json()
        identifier = registered["artifact"]["artifact_id"]
        assert registered["report"]["fit"]["scope"] == "training_only"
        assert registered["report"]["evaluation"][0]["metrics"]["output_error"]["rmse_per_coordinate"][0] < 1e-12
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        for name, definition in schema["components"]["schemas"].items():
            if name.startswith("Identification"):
                assert all(value.get("description") for value in definition["properties"].values()), name
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get("/pod-identifications/" + identifier).json() == registered
        downloaded = client.get("/pod-identifications/" + identifier + "/model")
        assert downloaded.status_code == 200
        assert downloaded.content.startswith(b"PK")
        (jobs / ".pod-identifications" / identifier / "identification.zip").write_bytes(b"changed")
        assert client.get("/pod-identifications/" + identifier + "/model").status_code == 422


@pytest.mark.parametrize("period", [True, "0.25", 0])
def test_bad_period_no_registration(tmp_path, period):
    request = body(tmp_path)
    request["sample_period_seconds"] = period
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/pod-identifications", json=request).status_code == 422
        assert not (tmp_path / "jobs/.pod-identifications").exists()


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504), ("INVALID", 422)])
def test_worker_error_mapping(tmp_path, monkeypatch, code, status):
    request = body(tmp_path)

    def fail(*args, **kwargs):
        raise ProjectionEvaluationError("POD_IDENTIFICATION_" + code, "测试错误")

    monkeypatch.setattr("dsnnml.service.pod_identification_store.identify_isolated", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/pod-identifications", json=request)
        assert response.status_code == status, response.text
        assert response.json()["error"]["code"] == "POD_IDENTIFICATION_" + code
        assert client.get("/jobs").json()["jobs"] == []


def test_missing_registration(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.get("/pod-identifications/podi-" + "0" * 32).status_code == 404
