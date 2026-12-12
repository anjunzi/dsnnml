"""Existing HTTP recovery after real owner exit at a complete SAC episode."""
import hashlib
import sys
from multiprocessing.process import BaseProcess

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_combination_service_exit import _interrupt
from tests.service.test_managed_sac_candidate_lifecycle import inputs
from tests.service.test_sac_simulation import wait


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real Linux owner and node exit")
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_candidate_midtraining_owner_exit_resumes_first_complete_episode(tmp_path, family):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    source = _interrupt(tmp_path / "exit", jobs, request, "thread", 1,
                        endpoint=f"/jobs/{parent}/sac-candidates")
    checkpoint = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    assert original
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(f"/jobs/{source}").json()["status"] == "failed"
        body = dict(idempotency_key="midtraining-owner-exit")
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = wait(api, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_episode"] == 1
        assert result["summary"]["resume_source_job_id"] == source
        assert result["summary"]["updates"] == 7
        assert api.get(f"/jobs/{target}/model").status_code == 200
        replay = api.post(f"/jobs/{source}/retry", json=body)
        assert replay.status_code == 202 and replay.json()["job_id"] == target
        assert replay.json()["idempotent_replay"]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("after_start", [False, True], ids=["before-start", "before-bind"])
def test_candidate_interrupted_launch_cannot_be_backfilled_or_retried(tmp_path, monkeypatch, family, after_start):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    original_start = BaseProcess.start
    interrupted, owned = [], []

    def start(process):
        if process.name.startswith("dsnnml-node-"):
            interrupted.append(process.name)
            if after_start:
                original_start(process)
                owned.append(process)
            raise OSError("synthetic OS startup failure before durable process binding")
        return original_start(process)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start)
            response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = wait(api, source)
        assert len(interrupted) == 1 and failed["status"] == "failed", failed
        assert all(not process.is_alive() for process in owned)
        assert api.get(f"/jobs/{source}/model").status_code != 200
        assert not list((jobs / source).rglob("*-resume.json"))
    for _ in range(2):
        with TestClient(create_app(jobs_dir=jobs)) as api:
            before = api.get("/jobs").json()
            body = dict(idempotency_key="interrupted-start")
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
            rejected = api.post(f"/jobs/{source}/retry", json=body)
            assert rejected.status_code == 409, rejected.text
            assert rejected.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert api.get("/jobs").json() == before
