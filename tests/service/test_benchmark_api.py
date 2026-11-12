import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.eval.test_benchmark_report import case


def test_report_digest_save_and_reopen(tmp_path):
    jobs = tmp_path / "jobs"
    body = {"cases": [case()]}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/benchmark/evaluate", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["report"]["all_passed"]
        assert report["request_sha256"] == _digest(body)
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        assert not report["model_execution_verified"] and not report["dataset_binding_verified"]
        saved = client.post("/benchmark/reports", json=body)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert type(receipt["created_jobs"]) is int and receipt["created_jobs"] == 0
        assert receipt["report_id"] == report["report_sha256"]
        assert client.post("/benchmark/reports", json=body).json() == receipt
        assert client.get("/jobs").json()["jobs"] == []
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name, value in schemas.items():
            if name.startswith("Benchmark"):
                assert all(p.get("description") for p in value["properties"].values()), name
    with TestClient(create_app(jobs_dir=jobs)) as client:
        downloaded = client.get(receipt["download_url"])
        assert downloaded.json() == report and "attachment" in downloaded.headers["content-disposition"]
        (jobs / "benchmark_reports" / (receipt["report_id"] + ".json")).write_text("{}")
        assert client.get(receipt["download_url"]).status_code == 409
        assert client.get("/benchmark/reports/" + "0" * 64).status_code == 404
        assert client.get("/benchmark/reports/invalid").status_code == 409


@pytest.mark.parametrize("mutation", ["bool", "string", "extra", "constant", "empty", "duplicate", "minimum"])
def test_invalid_request_is_422(tmp_path, mutation):
    value = copy.deepcopy(case())
    if mutation == "bool":
        value["predictions"][0] = True
    elif mutation == "string":
        value["metrics"][0]["threshold"] = "0.99"
    elif mutation == "extra":
        value["model_path"] = "external"
    elif mutation == "constant":
        value["targets"] = [1, 1, 1]
    elif mutation == "empty":
        value["targets"] = []
    elif mutation == "duplicate":
        value["metrics"] *= 2
    else:
        value["min_pass"] = 2
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for route in ("evaluate", "reports"):
            response = client.post("/benchmark/" + route, json={"cases": [value]})
            assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_save_failure_does_not_claim_persistence(tmp_path, monkeypatch):
    from dsnnml.service import benchmark_api

    def fail(*args):
        raise OSError("injected write failure")

    monkeypatch.setattr(benchmark_api.AnalysisReportStore, "put", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/benchmark/reports", json={"cases": [case()]})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "BENCHMARK_REPORT_WRITE_FAILED"
        assert not (tmp_path / "jobs" / "benchmark_reports").exists()


def test_small_scale_r2_and_mape_through_http(tmp_path):
    value = case()
    value.update(targets=[2e-9, 3e-9, 4e-9], predictions=[1e-9, 2e-9, 3e-9],
                 metrics=[dict(name="r2", threshold=-1), dict(name="mape", threshold=50)])
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/benchmark/evaluate", json={"cases": [value]})
        assert response.status_code == 200, response.text
        metrics = response.json()["report"]["cases"][0]["metric_results"]
        assert [v["value"] for v in metrics] == pytest.approx([-.5, (1/2+1/3+1/4)/3*100])
        assert client.get("/jobs").json()["jobs"] == []
