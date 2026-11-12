"""Coverage binds candidate/retry/fresh Run data, not the parent's windows."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.logger import TrainingLogger
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_candidate_api import _body, _hashes
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


def test_candidate_retry_and_fresh_retrain_coverage(tmp_path, monkeypatch):
    training, parent_artifact = training_request(tmp_path, "designed")
    training["initialization_policy"] = "fresh"
    jobs = tmp_path / "jobs"
    # In-process production runner makes the test-only logger fault observable.
    # Numerical coverage still executes in its real isolated subprocess.
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        parent, _ = _submit(client, training)
        candidate = _body(tmp_path)
        candidate.pop("assessment")
        assert candidate["epochs"] == 2
        args = dict(split="train", columns=[0],
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))

        def evaluate(job, artifact):
            return client.post(f"/coverage/lstm-runs/{job}/evaluate", json={
                **args, "dataset_sha256": artifact["checksum"][7:]})

        parent_report = evaluate(parent, parent_artifact)
        assert parent_report.status_code == 200, parent_report.text
        original = TrainingLogger.epoch

        def fail_second_epoch(self, record):
            if record["epoch"] == 2:
                raise RuntimeError("coverage test failure after owned checkpoint")
            return original(self, record)

        with monkeypatch.context() as patch:
            patch.setattr(TrainingLogger, "epoch", fail_second_epoch)
            submitted = client.post(f"/jobs/{parent}/candidates", json=candidate)
            assert submitted.status_code == 202, submitted.text
            failed = submitted.json()["job_id"]
            assert _wait(client, failed)["status"] == "failed"
        assert evaluate(failed, candidate["artifact"]).status_code == 409
        retried = client.post(f"/jobs/{failed}/retry", json={"reason": "coverage source verification"})
        assert retried.status_code == 202, retried.text
        child = retried.json()["job_id"]
        result = _wait(client, child)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 1
        assert result["summary"]["incremental"]["parent_job_id"] == parent
        restarted = client.post(f"/jobs/{child}/retrain", json={})
        assert restarted.status_code == 202, restarted.text
        fresh = restarted.json()["job_id"]
        fresh_result = _wait(client, fresh)
        assert fresh_result["status"] == "succeeded", fresh_result.get("error")
        assert "incremental" not in fresh_result["summary"]
        before = {job: _hashes(jobs / job) for job in (parent, failed, child, fresh)}
        reports = []
        for job in (child, fresh):
            response = evaluate(job, candidate["artifact"])
            assert response.status_code == 200, response.text
            report = response.json()
            assert report["run_binding"]["job_id"] == job
            assert report["run_binding"]["dataset_sha256"] == candidate["artifact"]["checksum"][7:]
            assert evaluate(job, parent_artifact).status_code == 409
            reports.append(report)
        assert reports[0]["numerical"]["window_fingerprint"] == reports[1]["numerical"]["window_fingerprint"]
        assert reports[0]["numerical"]["window_fingerprint"] != parent_report.json()["numerical"]["window_fingerprint"]
        assert reports[0]["run_binding"]["order_id"] != reports[1]["run_binding"]["order_id"]
        assert len(client.get("/jobs").json()["jobs"]) == 4
        assert before == {job: _hashes(jobs / job) for job in before}
