import pytest
from fastapi.testclient import TestClient

from dsnnml.service import benchmark_data
from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import CandidateParentError
from tests.service.test_benchmark_data import args


@pytest.mark.parametrize("error,status,code", [
    (ValueError("bad source"), 409, "BENCHMARK_SOURCE_INVALID"),
    (TimeoutError("expired"), 504, "BENCHMARK_TIMEOUT"),
    (RuntimeError("busy"), 503, "BENCHMARK_BUSY"),
    (CandidateParentError("MISSING", "缺失", 404), 404, "BENCHMARK_SOURCE_INVALID"),
])
def test_errors_are_documented_and_create_no_jobs(tmp_path, monkeypatch, error, status, code):
    value = dict(args(tmp_path), model_sha256="a" * 64)
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(benchmark_data, "evaluate_benchmark_parquet", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for suffix in ("evaluate", "reports"):
            response = client.post("/benchmark/sources/source/" + suffix, json=value)
            assert response.status_code == status, response.text
            assert response.json()["error"]["code"] == code
        paths = client.get("/openapi.json").json()["paths"]
        assert str(status) in paths["/benchmark/sources/{job_id}/evaluate"]["post"]["responses"]
        assert client.get("/jobs").json()["jobs"] == []
        assert not (tmp_path / "jobs" / "benchmark_source_reports").exists()
