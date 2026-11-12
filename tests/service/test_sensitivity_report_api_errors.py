import pytest
from fastapi.testclient import TestClient

from dsnnml.service import sensitivity_api as api
from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_report_store import SensitivityReportStore
from tests.inference.test_sensitivity import options, request
from tests.service.test_sensitivity_report_store import report


def test_write_error_no_success_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "evaluate", lambda *args: report())
    def failed(*args):
        raise OSError("disk unavailable")
    monkeypatch.setattr(SensitivityReportStore, "put", failed)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/sensitivity/sources/source/reports", json={
            "model_sha256": "0" * 64, "analysis": request(), "selection": options()})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "SENSITIVITY_REPORT_WRITE_FAILED"
        assert "persisted" not in response.json()


@pytest.mark.parametrize("report_id,status", [("0" * 64, 404), ("invalid", 409)])
def test_download_error_and_schema(tmp_path, report_id, status):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.get("/sensitivity/reports/" + report_id).status_code == status
        doc = client.get("/openapi.json").json()
        save = doc["paths"]["/sensitivity/sources/{job_id}/reports"]["post"]["responses"]
        assert {"201", "404", "409", "422", "503", "504"} <= set(save)
        fields = doc["components"]["schemas"]["SensitivityReportRef"]["properties"]
        assert all(field.get("description") for field in fields.values())
        assert client.get("/jobs").json()["jobs"] == []
