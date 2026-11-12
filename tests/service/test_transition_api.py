import pyarrow as pa
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.service.test_coverage_parquet import request as parquet_request
from tests.service.test_service import _production_request, _wait_terminal
from tests.service.test_transition_worker import source


def test_public_dual_inference_save_reopen_and_schema(tmp_path):
    high, low, body = source(tmp_path)
    pending = [high, low]

    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pending.pop(0))
        return {"training_performed": False}

    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs, runner=deliver)
    with TestClient(app) as client:
        for side in ("high", "low"):
            response = client.post("/production-orders", json=_production_request(requested_delivery_format="onnx"))
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            assert _wait_terminal(client, job)["status"] == "succeeded"
            body[side].pop("model_id")
            body[side]["job_id"] = job
        response = client.post("/transitions/evaluate", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["report"]["outputs"] == [[11.], [7.], [3.]]
        for value in (report, report["report"]):
            assert value["report_sha256"] == _digest({k: v for k, v in value.items() if k != "report_sha256"})
        saved = client.post("/transitions/reports", json=body)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert receipt["report_id"] == report["report_sha256"]
        assert client.get(receipt["download_url"]).json() == report
        artifact = parquet_request(tmp_path, pa.table({"x": [1., 1., 1.], "t": [0., .5, 1.]}))["artifact"]
        dataset_body = dict(high=body["high"], low=body["low"], window=body["window"], artifact=artifact,
                            input_columns=["x"], time_column="t", row_start=0, row_stop=3)
        bound = client.post("/transitions/datasets/evaluate", json=dataset_body)
        assert bound.status_code == 200, bound.text
        dataset_report = bound.json()
        assert dataset_report["evaluation"] == report
        assert dataset_report["dataset_binding_verified"]
        assert dataset_report["report_sha256"] == _digest({k: v for k, v in dataset_report.items() if k != "report_sha256"})
        saved_dataset = client.post("/transitions/datasets/reports", json=dataset_body)
        assert saved_dataset.status_code == 201, saved_dataset.text
        dataset_receipt = saved_dataset.json()
        assert dataset_receipt["report_id"] == dataset_report["report_sha256"]
        assert client.get(dataset_receipt["download_url"]).json() == dataset_report
        dataset_task_body = dict(dataset_body, idempotency_key="dataset-report")
        queued_dataset = client.post("/transitions/datasets/tasks", json=dataset_task_body)
        assert queued_dataset.status_code == 202, queued_dataset.text
        dataset_task_id = queued_dataset.json()["task_id"]
        app.state.transition_dataset_tasks._futures[dataset_task_id].result(timeout=30)
        dataset_task = client.get("/transitions/datasets/tasks/" + dataset_task_id).json()
        assert dataset_task["status"] == "succeeded", dataset_task
        assert client.get(dataset_task["download_url"]).json() == dataset_report
        assert client.post("/transitions/datasets/tasks", json=dataset_task_body).json()["idempotent_replay"]
        assert client.post("/transitions/datasets/tasks", json={**dataset_task_body, "row_stop": 2}).status_code == 409
        assert client.post("/transitions/datasets/evaluate", json={**dataset_body, "row_start": True}).status_code == 422
        assert client.post("/transitions/datasets/evaluate", json={**dataset_body, "time_column": "x"}).status_code == 409
        task_body = dict(body, idempotency_key="same-report")
        queued = client.post("/transitions/tasks", json=task_body)
        assert queued.status_code == 202, queued.text
        task_id = queued.json()["task_id"]
        app.state.transition_tasks._futures[task_id].result(timeout=30)
        task = client.get("/transitions/tasks/" + task_id).json()
        assert task["status"] == "succeeded", task
        assert task["report_id"] == receipt["report_id"]
        assert client.get(task["download_url"]).json() == report
        assert client.post("/transitions/tasks", json=task_body).json()["idempotent_replay"]
        assert client.post("/transitions/tasks", json={**task_body, "times": [0., .2, 1.]}).status_code == 409
        assert client.post("/transitions/evaluate", json={**body, "times": [True, .5, 1]}).status_code == 422
        assert client.post("/transitions/evaluate", json={**body, "times": [1., .5, 0.]}).status_code == 409
        assert len(client.get("/jobs").json()["jobs"]) == 2
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name, schema in schemas.items():
            if name.startswith("Transition"):
                assert all(p.get("description") for p in schema["properties"].values()), name
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get("/transitions/datasets/tasks/" + dataset_task_id).json()["status"] == "succeeded"
        assert client.post("/transitions/datasets/tasks", json=dataset_task_body).json()["task_id"] == dataset_task_id
        assert client.get(dataset_receipt["download_url"]).json() == dataset_report
        dataset_path = jobs / "transition_dataset_reports" / (dataset_receipt["report_id"] + ".json")
        dataset_path.write_text("{}")
        assert client.get(dataset_receipt["download_url"]).status_code == 409
        assert client.get("/transitions/datasets/reports/" + "0" * 64).status_code == 404
        assert client.get(receipt["download_url"]).json() == report
        assert client.get("/transitions/tasks/" + task_id).json()["status"] == "succeeded"
        assert client.post("/transitions/tasks", json=task_body).json()["task_id"] == task_id
        path = jobs / "transition_reports" / (receipt["report_id"] + ".json")
        path.write_text("{}")
        assert client.get(receipt["download_url"]).status_code == 409
        assert client.get("/transitions/reports/" + "0" * 64).status_code == 404
