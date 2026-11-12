"""Actual tiny SAC deliveries, not injected delivery fixtures."""

import hashlib
import time

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_trained_policy_analysis_and_reopen(tmp_path, family):
    training, _ = body(tmp_path, family)
    parameters = training["recipe_snapshot"]["nodes"][0]["parameters"]
    assert training["device"] == "cpu"
    assert parameters["episodes"] == 2 and parameters["horizon"] == 4
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=training)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        trained = wait(client, source)
        assert trained["status"] == "succeeded", trained
        assert trained["summary"]["updates"] == 7
        model = client.get(f"/jobs/{source}/model")
        assert model.status_code == 200, model.text
        digest = hashlib.sha256(model.content).hexdigest()
        value = dict(
            model_sha256=digest,
            analysis=dict(method="morris", bounds=[[-.5, .5]],
                          input_names=["position"], sample_count=4, seed=42),
            selection=dict(output_index=0, input_units=["1"],
                           output_name="command", output_unit="1"),
        )
        synchronous = client.post(f"/sensitivity/sources/{source}/evaluate", json=value)
        assert synchronous.status_code == 200, synchronous.text
        expected = synchronous.json()
        submitted = client.post(f"/sensitivity/sources/{source}/tasks", json={
            **value, "idempotency_key": "trained-policy"})
        assert submitted.status_code == 202, submitted.text
        task = submitted.json()["task_id"]
        for _ in range(200):
            status = client.get(f"/sensitivity/tasks/{task}").json()
            if status["status"] in ("succeeded", "failed", "canceled"):
                break
            time.sleep(.1)
        assert status["status"] == "succeeded", status
        report = client.get(status["download_url"])
        assert report.status_code == 200, report.text
        assert report.json() == expected
        assert expected["source"]["job_id"] == source
        assert expected["source"]["model_sha256"] == digest
        assert expected["report"]["evaluated_rows"] == 8
        assert expected["report"]["ranking"] == ["position"]
        assert not expected["training_performed"]
        assert not expected["physical_semantics_verified"]
        assert expected["created_jobs"] == 0
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert hashlib.sha256(client.get(f"/jobs/{source}/model").content).hexdigest() == digest
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(f"/sensitivity/tasks/{task}").json()["status"] == "succeeded"
        assert client.get(status["download_url"]).json() == expected
        assert client.get(f"/jobs/{source}").json()["summary"] == trained["summary"]
