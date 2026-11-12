"""Real tiny policies, not a certificate of closed-loop stability."""

import hashlib

import numpy as np
import onnxruntime as ort
import pyarrow as pa
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_coverage_parquet import request as parquet_request
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


def test_trained_dual_policy_transition_and_reopen(tmp_path):
    jobs = tmp_path / "jobs"
    inputs = np.array([[-.4], [0.], [.3]], dtype=np.float32)
    refs, outputs, summaries = [], [], {}
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        for family in ("preset", "designed"):
            root = tmp_path / family
            root.mkdir()
            request, _ = body(root, family)
            parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
            assert request["device"] == "cpu" and parameters["episodes"] == 2 and parameters["horizon"] == 4
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            trained = wait(client, job)
            assert trained["status"] == "succeeded", trained
            assert trained["summary"]["updates"] == 7
            summaries[job] = trained["summary"]
            model = client.get(f"/jobs/{job}/model")
            assert model.status_code == 200
            digest = hashlib.sha256(model.content).hexdigest()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(model.content, sess_options=options, providers=["CPUExecutionProvider"])
            outputs.append(np.array([session.run(None, {session.get_inputs()[0].name: row.reshape(1, -1)})[0][0]
                                     for row in inputs], dtype=np.float64))
            refs.append(dict(job_id=job, model_sha256=digest, input_names=["position"], input_units=["1"],
                             output_names=["command"], output_units=["1"]))
        request = dict(high=refs[0], low=refs[1], inputs=inputs.tolist(), times=[0., .25, 1.],
                       window=dict(t_start=0., t_end=1., smoothness="c2"))
        response = client.post("/transitions/evaluate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        tau = np.array(request["times"], dtype=np.float64)
        weights = 1 - (6 * tau**5 - 15 * tau**4 + 10 * tau**3)
        expected = weights[:, None] * outputs[0] + (1 - weights[:, None]) * outputs[1]
        np.testing.assert_allclose(report["report"]["outputs"], expected, rtol=0, atol=1e-7)
        for key, values in zip(("high_outputs", "low_outputs"), outputs):
            np.testing.assert_allclose(report["report"][key], values, rtol=0, atol=1e-7)
        saved = client.post("/transitions/reports", json=request)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert client.get(receipt["download_url"]).json() == report
        task_request = dict(request, idempotency_key="trained-dual")
        queued = client.post("/transitions/tasks", json=task_request)
        assert queued.status_code == 202, queued.text
        task_id = queued.json()["task_id"]
        app.state.transition_tasks._futures[task_id].result(timeout=30)
        result = client.get("/transitions/tasks/" + task_id).json()
        assert result["status"] == "succeeded", result
        assert result["report_id"] == receipt["report_id"]
        assert client.get(result["download_url"]).json() == report
        assert client.post("/transitions/tasks", json=task_request).json()["idempotent_replay"]
        invalid = dict(task_request, idempotency_key="invalid-semantics",
                       low=dict(refs[1], output_units=["incompatible-unit"]))
        failed = client.post("/transitions/tasks", json=invalid)
        assert failed.status_code == 202, failed.text
        failed_id = failed.json()["task_id"]
        app.state.transition_tasks._futures[failed_id].result(timeout=30)
        failed = client.get("/transitions/tasks/" + failed_id).json()
        assert failed["status"] == "failed" and failed["report_id"] is None
        assert failed["download_url"] is None
        assert len(list((jobs / "transition_reports").glob("*.json"))) == 1
        artifact = parquet_request(tmp_path, pa.table({"position": inputs[:, 0], "time": request["times"]}))["artifact"]
        dataset_request = dict(high=refs[0], low=refs[1], artifact=artifact, input_columns=["position"],
                               time_column="time", row_start=0, row_stop=3, window=request["window"])
        bound = client.post("/transitions/datasets/evaluate", json=dataset_request)
        assert bound.status_code == 200, bound.text
        bound_report = bound.json()
        assert bound_report["evaluation"] == report
        assert bound_report["dataset_binding_verified"]
        assert bound_report["dataset"]["checksum"] == artifact["checksum"]
        dataset_task_request = dict(dataset_request, idempotency_key="trained-dataset")
        queued = client.post("/transitions/datasets/tasks", json=dataset_task_request)
        assert queued.status_code == 202, queued.text
        dataset_id = queued.json()["task_id"]
        app.state.transition_dataset_tasks._futures[dataset_id].result(timeout=30)
        dataset_result = client.get("/transitions/datasets/tasks/" + dataset_id).json()
        assert dataset_result["status"] == "succeeded", dataset_result
        assert client.get(dataset_result["download_url"]).json() == bound_report
        bad_file_request = dict(dataset_task_request, idempotency_key="wrong-file-digest",
                                artifact=dict(artifact, checksum="sha256:" + "0" * 64))
        bad_file = client.post("/transitions/datasets/tasks", json=bad_file_request)
        assert bad_file.status_code == 202, bad_file.text
        bad_file_id = bad_file.json()["task_id"]
        app.state.transition_dataset_tasks._futures[bad_file_id].result(timeout=30)
        bad_file = client.get("/transitions/datasets/tasks/" + bad_file_id).json()
        assert bad_file["status"] == "failed" and bad_file["report_id"] is None
        assert bad_file["download_url"] is None
        assert len(list((jobs / "transition_dataset_reports").glob("*.json"))) == 1
        for ref in refs:
            job = ref["job_id"]
            assert hashlib.sha256(client.get(f"/jobs/{job}/model").content).hexdigest() == ref["model_sha256"]
            assert client.get(f"/jobs/{job}").json()["summary"] == summaries[job]
        assert len(client.get("/jobs").json()["jobs"]) == 2
    with TestClient(create_app(jobs_dir=jobs)) as client:
        assert client.get(dataset_result["download_url"]).json() == bound_report
        for task_body, identity, status in ((dataset_task_request, dataset_id, "succeeded"),
                                             (bad_file_request, bad_file_id, "failed")):
            replay = client.post("/transitions/datasets/tasks", json=task_body).json()
            assert replay["task_id"] == identity and replay["status"] == status and replay["idempotent_replay"]
        assert client.get(receipt["download_url"]).json() == report
        assert client.get("/transitions/tasks/" + task_id).json()["status"] == "succeeded"
        assert client.post("/transitions/tasks", json=task_request).json()["task_id"] == task_id
        replay = client.post("/transitions/tasks", json=invalid).json()
        assert replay["status"] == "failed" and replay["idempotent_replay"] and replay["task_id"] == failed_id
