import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_real_run_pool_binding_without_retraining(tmp_path, family, monkeypatch):
    training, artifact = body(tmp_path, family)
    parameters = training["recipe_snapshot"]["nodes"][0]["parameters"]
    assert parameters["episodes"] == 2 and parameters["horizon"] == 4 and training["device"] == "cpu"
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        created = client.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        job_id = created.json()["job_id"]
        trained = wait(client, job_id)
        assert trained["status"] == "succeeded", trained
        value = dict(environment_sha256=artifact["checksum"][7:], member="train_initial_states",
                     columns=[0], row_start=0, row_stop=2,
                     parameters=dict(bounds=[[-1, 1]], input_names=["position"], input_units=["1"], n_bins=4))
        url = f"/coverage/sac-runs/{job_id}/evaluate"
        response = client.post(url, json=value)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["training_pool_binding_verified"] and not report["visited_states_verified"]
        assert report["run_binding"]["job_id"] == job_id
        assert report["run_binding"]["environment_sha256"] == artifact["checksum"][7:]
        assert report["source_report"]["coverage"]["report"]["boundary_coverage"] == 1
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        assert type(report["created_jobs"]) is int and report["created_jobs"] == 0
        saved = client.post(f"/coverage/sac-runs/{job_id}/reports", json=value)
        assert saved.status_code == 201, saved.text
        receipt = saved.json()
        assert receipt["report_id"] == report["report_sha256"]
        assert client.get(receipt["download_url"]).json() == report
        validation = client.post(url, json={**value, "member": "validation_initial_states"})
        assert validation.status_code == 200, validation.text
        assert not validation.json()["training_pool_binding_verified"]
        assert client.get(f"/jobs/{job_id}").json()["summary"] == trained["summary"]
        assert len(client.get("/jobs").json()["jobs"]) == 1
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("SACRunCoverageRequest", "SACRunCoverageBinding", "SACRunCoverageResponse"):
            assert all(prop.get("description") for prop in schemas[name]["properties"].values())
        # Force a changed delivery only after genuine authority and numerical
        # checks; the final check must refuse to hand off this stale report.
        from dsnnml.service import coverage_sac_run

        original = coverage_sac_run.evaluate_coverage_source
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            model = app.state.manager.model_path(job_id)
            model.write_bytes(b"changed")
            return result
        with monkeypatch.context() as patch:
            patch.setattr(coverage_sac_run, "evaluate_coverage_source", changed)
            assert client.post(url, json=value).status_code == 409
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.get(receipt["download_url"]).json() == report
        assert client.post(url, json=value).status_code == 409
        target = tmp_path / "jobs" / "coverage_run_reports" / (receipt["report_id"] + ".json")
        target.write_text("{}")
        assert client.get(receipt["download_url"]).status_code == 409


def test_requested_digest_must_match_preview_before_coverage(monkeypatch):
    from dsnnml.service import coverage_sac_run

    class Repository:
        def get_run_with_order(self, job_id):
            return {}
    monkeypatch.setattr(coverage_sac_run, "sac_parent_preview", lambda *a, **k: {"environment_sha256": "a" * 64})
    with pytest.raises(ValueError, match="environment"):
        coverage_sac_run.evaluate_sac_run_coverage(Repository(), "unused", "job", environment_sha256="b" * 64,
            member="train_initial_states", columns=[0], row_start=0, row_stop=1, parameters={})


def test_unknown_run_and_extra_path_rejected(tmp_path):
    value = dict(environment_sha256="a" * 64, member="train_initial_states", columns=[0], row_start=0, row_stop=1,
                 parameters=dict(bounds=[[-1, 1]], input_names=["position"], input_units=["1"]))
    original = copy.deepcopy(value)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        url = "/coverage/sac-runs/missing/evaluate"
        assert client.post(url, json=value).status_code == 409
        assert client.post(url, json={**value, "artifact": {"uri": "other.npz"}}).status_code == 422
        assert client.get("/coverage/sac-runs/reports/" + "a" * 64).status_code == 404
        assert client.get("/coverage/sac-runs/reports/not-a-digest").status_code == 409
        assert value == original
