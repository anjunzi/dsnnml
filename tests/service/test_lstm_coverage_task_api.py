"""Real CPU source, public task submission, report and application reopen."""

import time

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


def test_public_coverage_task_and_reopen(tmp_path):
    training, artifact = training_request(tmp_path, "preset")
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        job, _ = _submit(client, training)
        args = dict(dataset_sha256=artifact["checksum"][7:], split="train", columns=[0], idempotency_key="public-once",
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
        url = f"/coverage/lstm-runs/{job}/tasks"
        response = client.post(url, json=args)
        assert response.status_code == 202, response.text
        task = response.json()["task_id"]
        task_url = "/coverage/lstm-runs/tasks/" + task
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            result = client.get(task_url).json()
            if result["status"] in {"succeeded", "failed", "canceled"}:
                break
            time.sleep(.05)
        assert result["status"] == "succeeded", result
        report = client.get(result["download_url"])
        assert report.status_code == 200
        assert report.json()["window_dataset_binding_verified"]
        assert client.post(url, json=args).json()["idempotent_replay"]
        assert client.post(url, json={**args, "split": "test"}).status_code == 409
        assert client.post(task_url + "/cancel").status_code == 409
        assert client.get("/coverage/lstm-runs/tasks/missing").status_code == 404
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("LSTMCoverageTaskSubmit", "LSTMCoverageTaskResponse"):
            assert all(p.get("description") for p in schemas[name]["properties"].values())
        assert len(client.get("/jobs").json()["jobs"]) == 1
    assert app.state.coverage_lstm_closed
    (tmp_path / "windows.parquet").unlink()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        replay = client.post(url, json=args)
        assert replay.status_code == 202 and replay.json()["task_id"] == task
        assert replay.json()["idempotent_replay"]
        assert client.get(result["download_url"]).json() == report.json()
