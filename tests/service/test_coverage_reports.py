import pytest
from fastapi.testclient import TestClient

from dsnnml.service.analysis_report_store import AnalysisReportStore
from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_report_store import SensitivityReportStore
from tests.service.test_coverage_source import request
from tests.service.test_sensitivity_report_store import report as sensitivity_report


def test_saved_report_reopens_without_source_and_detects_corruption(tmp_path):
    value = request(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        expected = client.post("/coverage/sources/evaluate", json=value).json()
        response = client.post("/coverage/sources/reports", json=value)
        assert response.status_code == 201, response.text
        saved = response.json()
        assert saved["persisted"] and type(saved["created_jobs"]) is int
        assert saved["report_id"] == expected["report_sha256"]
        assert client.post("/coverage/sources/reports", json=value).json() == saved
        assert client.get(saved["download_url"]).json() == expected
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        assert all(p.get("description") for p in schema["components"]["schemas"]["CoverageReportRef"]["properties"].values())
    # Only remove the source created by this test. Download must use stored bytes.
    (tmp_path / "source.npz").unlink()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        downloaded = client.get(saved["download_url"])
        assert downloaded.status_code == 200 and downloaded.json() == expected
        assert "attachment" in downloaded.headers["content-disposition"]
        assert client.post("/coverage/sources/reports", json=value).status_code == 422
        assert client.get("/coverage/reports/" + "0" * 64).status_code == 404
        assert client.get("/coverage/reports/not-a-digest").status_code == 409
        (jobs / "coverage_reports" / (saved["report_id"] + ".json")).write_text("{}")
        assert client.get(saved["download_url"]).status_code == 409


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_publish_failure_does_not_claim_saved(tmp_path, monkeypatch, operation):
    from dsnnml.service import analysis_report_store

    value = request(tmp_path)
    jobs = tmp_path / "jobs"
    def fail(*args, **kwargs):
        raise OSError("injected write failure")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        with monkeypatch.context() as patch:
            patch.setattr(analysis_report_store.os, operation, fail)
            response = client.post("/coverage/sources/reports", json=value)
            assert response.status_code == 409, response.text
        assert list((jobs / "coverage_reports").iterdir()) == []
        assert client.post("/coverage/sources/reports", json=value).status_code == 201


def test_stores_refuse_other_analysis_contracts(tmp_path):
    root = tmp_path / "reports"
    original = sensitivity_report()
    key = SensitivityReportStore(root).put(original)
    store = AnalysisReportStore(root, contract="service-coverage-source-v1")
    with pytest.raises(ValueError, match="contract"):
        store.get(key)
    with pytest.raises(ValueError, match="contract"):
        store.put(original)
    assert SensitivityReportStore(root).get(key) == original
