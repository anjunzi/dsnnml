import pytest
from fastapi.testclient import TestClient

from dsnnml.service import transition_source
from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import CandidateParentError


@pytest.mark.parametrize("error,status,code", [
    (ValueError("bad source"), 409, "TRANSITION_INVALID"),
    (TimeoutError("expired"), 504, "TRANSITION_TIMEOUT"),
    (RuntimeError("busy"), 503, "TRANSITION_BUSY"),
    (CandidateParentError("MISSING", "缺失", 404), 404, "TRANSITION_SOURCE_INVALID"),
])
def test_errors_without_jobs_or_reports(tmp_path, monkeypatch, error, status, code):
    ref = dict(job_id="source", model_sha256="a" * 64, input_names=["x"], input_units=["1"],
               output_names=["y"], output_units=["1"])
    body = dict(high=ref, low=ref, inputs=[[1.]], times=[0.], window=dict(t_start=0., t_end=1., smoothness="c1"))

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(transition_source, "evaluate_transition_sources", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for suffix in ("evaluate", "reports"):
            response = client.post("/transitions/" + suffix, json=body)
            assert response.status_code == status, response.text
            assert response.json()["error"]["code"] == code
        assert client.get("/jobs").json()["jobs"] == []
        assert not (tmp_path / "jobs" / "transition_reports").exists()
