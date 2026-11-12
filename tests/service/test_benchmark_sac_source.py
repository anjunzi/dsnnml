"""Actual tiny CPU SAC delivery; policy output error is not closed-loop reward."""

import hashlib

import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_trained_policy_benchmark_and_report_reopen(tmp_path, family):
    training, _ = body(tmp_path, family)
    parameters = training["recipe_snapshot"]["nodes"][0]["parameters"]
    assert training["device"] == "cpu" and parameters["episodes"] == 2 and parameters["horizon"] == 4
    states = np.array([[-.4], [0.], [.3]], dtype=np.float32)
    targets = np.array([.1, -.1, .2], dtype=np.float32)
    path = tmp_path / "evaluation.parquet"
    pq.write_table(pa.table({"state": states[:, 0], "reference_action": targets}), path)
    artifact = ArtifactRef.from_local_file("policy-reference", path, kind="dataset", format="parquet",
                                         metadata={"contract_id": "timeseries-supervised-v1"}).to_dict()
    jobs = tmp_path / "jobs"
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        submitted = client.post("/production-orders", json=training)
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        trained = wait(client, job)
        assert trained["status"] == "succeeded", trained
        assert trained["summary"]["updates"] == 7
        model = client.get(f"/jobs/{job}/model")
        assert model.status_code == 200
        digest = hashlib.sha256(model.content).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(model.content, sess_options=options, providers=["CPUExecutionProvider"])
        predictions = np.array([session.run(None, {session.get_inputs()[0].name: row.reshape(1, -1)})[0][0, 0]
                                for row in states], dtype=np.float64)
        expected_rmse = float(np.sqrt(np.mean((predictions - targets.astype(np.float64)) ** 2)))
        request = dict(model_sha256=digest, artifact=artifact, input_columns=["state"], target_column="reference_action",
            row_start=0, row_stop=3, case=dict(name="policy-output-reference", metrics=[dict(name="rmse", threshold=10)],
            pass_rule="all", min_pass=1, output_index=0, input_names=["position"], input_units=["1"],
            output_name="command", output_unit="1"))
        url = f"/benchmark/sources/{job}"
        response = client.post(url + "/evaluate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        metric = report["evaluation"]["report"]["report"]["cases"][0]["metric_results"][0]
        assert metric["value"] == pytest.approx(expected_rmse, abs=1e-7)
        assert report["dataset_binding_verified"] and not report["independent_holdout_verified"]
        assert report["evaluation"]["source"]["model_sha256"] == digest
        saved = client.post(url + "/reports", json=request)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert client.get(receipt["download_url"]).json() == report
        task_request = dict(request, idempotency_key="trained-policy")
        queued = client.post(url + "/tasks", json=task_request)
        assert queued.status_code == 202, queued.text
        task_id = queued.json()["task_id"]
        app.state.benchmark_tasks._futures[task_id].result(timeout=30)
        task = client.get("/benchmark/sources/tasks/" + task_id).json()
        assert task["status"] == "succeeded", task
        assert task["report_id"] == receipt["report_id"]
        assert client.get(task["download_url"]).json() == report
        assert client.post(url + "/tasks", json=task_request).json()["idempotent_replay"]

        invalid = dict(task_request, idempotency_key="bad-data",
                       artifact=dict(artifact, checksum="sha256:" + "0" * 64))
        queued = client.post(url + "/tasks", json=invalid)
        assert queued.status_code == 202, queued.text
        failed_id = queued.json()["task_id"]
        app.state.benchmark_tasks._futures[failed_id].result(timeout=30)
        failed = client.get("/benchmark/sources/tasks/" + failed_id).json()
        assert failed["status"] == "failed" and failed["error_code"] == "ANALYSIS_FAILED"
        assert failed["report_id"] is None and failed["download_url"] is None
        assert len(list((jobs / "benchmark_source_reports").glob("*.json"))) == 1
        assert hashlib.sha256(client.get(f"/jobs/{job}/model").content).hexdigest() == digest
        assert client.get(f"/jobs/{job}").json()["summary"] == trained["summary"]
        assert len(client.get("/jobs").json()["jobs"]) == 1
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(receipt["download_url"]).json() == report
        assert client.get("/benchmark/sources/tasks/" + task_id).json()["status"] == "succeeded"
        assert client.post(url + "/tasks", json=task_request).json()["task_id"] == task_id
        replay = client.post(url + "/tasks", json=invalid).json()
        assert replay["task_id"] == failed_id and replay["idempotent_replay"]
        assert replay["status"] == "failed"
