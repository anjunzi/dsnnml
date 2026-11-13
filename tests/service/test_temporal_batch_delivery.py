"""Completed batch-mode training survives repeated native delivery failures."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service import test_temporal_candidate_api as base
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_temporal_batch_lifecycle import submission
from tests.service.test_temporal_candidate_batch_api import settled


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("derived", [False, True])
def test_complete_training_delivery_retry_owns_progress(tmp_path, monkeypatch, candidate, derived):
    jobs = tmp_path / "jobs"
    control = tmp_path / "node-fault.json"
    configure(control)
    snapshots = {}

    def progress(job):
        root = jobs / job / "checkpoints/in_progress"
        manifest = json.loads(next(root.glob("*-resume.json")).read_text())
        payload = torch.load(root / manifest["checkpoint_file"], weights_only=True)
        return payload["candidate_state" if candidate else "ordinary_state"]

    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as client:
        url, value, parent = submission(client, tmp_path, candidate, derived, monkeypatch)
        parent_before = base.hashes(jobs / parent) if parent else None
        with monkeypatch.context():
            failure = dict(mode="native", names=["model.pt"], message="test temporal native delivery failure")
            configure(control, **failure)
            for attempt in range(2):
                response = client.post(url, json=value)
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                failed = settled(client, source)
                assert failed["status"] == "failed" and "native delivery failure" in failed["error"], failed
                assert client.get(f"/jobs/{source}/model").status_code == 409
                saved = progress(source)
                assert saved["completed_epoch"] == 2 and saved["batch_progress"] is None
                assert len(saved["history"]) == 2
                snapshots[source] = base.hashes(jobs / source / "checkpoints/in_progress")
                if attempt == 0:
                    expected = saved
                    configure(control, **failure, forbid_updates=True)
                else:
                    assert saved["history"] == expected["history"]
                    assert all(torch.equal(v, saved["best_state_dict"][k])
                               for k, v in expected["best_state_dict"].items())
                url, value = f"/jobs/{source}/retry", {}

    # Real isolated workers, with the optimizer guard in the worker itself.
    configure(control, forbid_updates=True)
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as client:
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = settled(client, target)
        assert actual["status"] == "succeeded", actual.get("error")
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 2 and info["resumed_from_batch"] == 0
            assert info["resume_source_job_id"] == source
        stage = next(s for s in client.get(f"/jobs/{target}/stages").json()
                     if s["component"] == "LSTMBlackbox")
        final = torch.load(stage["artifacts"]["checkpoint"], weights_only=True)
        assert final["history"] == expected["history"]
        assert all(torch.equal(v, final["state_dict"][k]) for k, v in expected["best_state_dict"].items())
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        for job, before in snapshots.items():
            assert base.hashes(jobs / job / "checkpoints/in_progress") == before
        if parent:
            assert base.hashes(jobs / parent) == parent_before
