import subprocess

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def request():
    return dict(dataset_sha256="a" * 64, split="train", columns=[0],
                parameters=dict(bounds=[[0, 1]], input_names=["x"], input_units=["1"]))


@pytest.mark.parametrize("error,status", [(ValueError("bad source"), 409), (RuntimeError("busy"), 503),
                                         (subprocess.TimeoutExpired("worker", 30), 504)])
def test_public_failure_contracts(tmp_path, monkeypatch, error, status):
    from dsnnml.service import lstm_coverage_source

    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(lstm_coverage_source, "evaluate_lstm_run_coverage", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for suffix in ("evaluate", "reports"):
            response = client.post("/coverage/lstm-runs/source/" + suffix, json=request())
            assert response.status_code == status, response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_missing_report_and_schema_guards(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.get("/coverage/lstm-runs/reports/" + "a" * 64).status_code == 404
        assert client.get("/coverage/lstm-runs/reports/bad").status_code == 409
        assert client.post("/coverage/lstm-runs/missing/evaluate", json=request()).status_code == 409
        assert client.post("/coverage/lstm-runs/missing/evaluate", json={**request(), "columns": [True]}).status_code == 422
        schema = client.get("/openapi.json").json()
        assert {"200", "409", "422", "503", "504"} <= set(schema["paths"]["/coverage/lstm-runs/{job_id}/evaluate"]["post"]["responses"])
