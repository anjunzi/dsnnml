from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize(
    "artifact",
    [
        {},
        {"artifact_id": "", "uri": "data.npz"},
        {"artifact_id": "   ", "uri": "data.npz"},
        {"artifact_id": {"value": "invalid"}, "uri": "data.npz"},
        {"artifact_id": "version-1"},
        {"artifact_id": "version-1", "uri": "   "},
        {"artifact_id": "version-1", "uri": 12},
    ],
)
def test_preflight_requires_an_identifiable_materialization(tmp_path, artifact):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post(
            "/datasets/validate",
            json={"contract_id": "continuous-lti-v1", "artifact": artifact},
        )
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []


def test_preflight_remote_uri_remains_a_reported_quality_issue(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post(
            "/datasets/validate",
            json={
                "contract_id": "continuous-lti-v1",
                "artifact": {"artifact_id": "version-1", "uri": "s3://bucket/data.npz"},
            },
        )
    assert response.status_code == 200
    assert response.json()["artifact_id"] == "version-1"
    assert not response.json()["valid"]
    assert response.json()["findings"][0]["code"] == "DATASET_ARTIFACT_NOT_LOCAL"
