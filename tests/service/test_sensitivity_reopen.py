import hashlib

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401
from tests.service.test_service import _production_request, _wait_terminal


@pytest.mark.usefixtures("registered")
def test_real_manager_order_and_report_survive_reopen(tmp_path):
    raw = (tmp_path / "linear.onnx").read_bytes()
    def delivery_fixture(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"fixture_delivery": True, "training_performed": False}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=delivery_fixture)) as client:
        response = client.post("/production-orders", json=_production_request())
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "succeeded"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(f"/jobs/{source}").json()["status"] == "succeeded"
        response = client.post(f"/sensitivity/sources/{source}/reports", json={
            "model_sha256": hashlib.sha256(raw).hexdigest(), "analysis": request(), "selection": options()})
        assert response.status_code == 201, response.text
        saved = response.json()
        assert saved["persisted"] and saved["created_jobs"] == 0
        assert len(client.get("/jobs").json()["jobs"]) == 1
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.get(saved["download_url"])
        assert response.status_code == 200, response.text
        assert response.json()["source"]["job_id"] == source
        assert response.json()["report_sha256"] == saved["report_id"]
        assert response.json()["report"]["metrics"]["mu_star"] == pytest.approx([3, 1], abs=1e-5)
        assert "attachment" in response.headers["content-disposition"]
        (jobs / "sensitivity_reports" / (saved["report_id"] + ".json")).write_text("{}")
        assert client.get(saved["download_url"]).status_code == 409
