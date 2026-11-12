import hashlib

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.inference import test_sensitivity as fixtures
from tests.service.test_benchmark_data import args
from tests.service.test_service import _production_request, _wait_terminal


def test_source_http_actual_inference_save_and_reopen(tmp_path):
    fixtures.registered.__wrapped__(tmp_path)
    raw = (tmp_path / "linear.onnx").read_bytes()
    body = dict(args(tmp_path), model_sha256=hashlib.sha256(raw).hexdigest())
    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"training_performed": False}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=deliver)) as client:
        source = client.post("/production-orders", json=_production_request(requested_delivery_format="onnx")).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "succeeded"
        url = f"/benchmark/sources/{source}"
        response = client.post(url + "/evaluate", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        for nested in (report["evaluation"], report["evaluation"]["report"]):
            assert nested["report_sha256"] == _digest({k: v for k, v in nested.items() if k != "report_sha256"})
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name, schema in schemas.items():
            if name.startswith("Benchmark"):
                assert all(p.get("description") for p in schema["properties"].values()), name
        assert report["dataset_binding_verified"] and not report["independent_holdout_verified"]
        assert report["evaluation"]["model_execution_verified"]
        assert report["evaluation"]["report"]["report"]["all_passed"]
        saved = client.post(url + "/reports", json=body)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert receipt["report_id"] == report["report_sha256"]
        assert client.get(receipt["download_url"]).json() == report
        assert client.post(url + "/evaluate", json={**body, "model_sha256": "0" * 64}).status_code == 409
        assert client.post(url + "/evaluate", json={**body, "row_start": True}).status_code == 422
        assert len(client.get("/jobs").json()["jobs"]) == 1
    (tmp_path / "timeseries.parquet").unlink()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(receipt["download_url"]).json() == report
        assert client.post(url + "/evaluate", json=body).status_code == 409
        path = jobs / "benchmark_source_reports" / (receipt["report_id"] + ".json")
        path.write_text("{}")
        assert client.get(receipt["download_url"]).status_code == 409
