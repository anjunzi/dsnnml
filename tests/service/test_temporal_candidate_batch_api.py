"""Public candidate batch recovery across a service-object reopen, not OS crash."""

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service import test_temporal_candidate_api as base
from tests.service.test_temporal_design_plan import recipe as derived_recipe


def settled(client, job):
    value = base.wait(client, job)
    future = client.app.state.manager._futures.get(job)
    if future:
        future.result(timeout=10)
    return value


@pytest.mark.parametrize("derived", [False, True])
def test_candidate_first_batch_reopen_matches_continuous(tmp_path, monkeypatch, derived):
    if derived:
        monkeypatch.setattr(base, "recipe", derived_recipe)
    jobs = tmp_path / "jobs"
    value = base.body(tmp_path)
    value["temporal_checkpoint_interval_batches"] = 1
    with TestClient(create_app(jobs_dir=jobs, runner=base.inline_runner())) as client:
        parent = base.parent_job(client, tmp_path)
        assert settled(client, parent)["status"] == "succeeded"
        parent_before = base.hashes(jobs / parent)
        response = client.post(f"/jobs/{parent}/candidates/validate", json=value)
        assert response.status_code == 200 and response.json()["eligible"], response.text
        original = RunCheckpointStore.save

        def fail(self, payload, **kwargs):
            original(self, payload, **kwargs)
            if "candidate_state" in payload and kwargs.get("completed_batches") == 1:
                raise OSError("test committed temporal candidate batch")

        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            response = client.post(f"/jobs/{parent}/candidates", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = settled(client, source)
        assert failed["status"] == "failed" and "committed temporal candidate batch" in failed["error"]
        source_before = base.hashes(jobs / source / "checkpoints/in_progress")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        expected = settled(client, direct)
        assert expected["status"] == "succeeded", expected.get("error")
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = settled(client, target)
        assert actual["status"] == "succeeded", actual.get("error")
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
            assert info["resume_source_job_id"] == source
        def snapshot(job):
            stage = next(s for s in client.get(f"/jobs/{job}/stages").json() if s["component"] == "LSTMBlackbox")
            return torch.load(stage["artifacts"]["checkpoint"], weights_only=True)
        left, right = snapshot(direct), snapshot(target)
        assert left["history"] == right["history"]
        assert all(torch.equal(v, right["state_dict"][k]) for k, v in left["state_dict"].items())
        assert actual["summary"]["candidate_assessment"]["datasets"] == expected["summary"]["candidate_assessment"]["datasets"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert base.hashes(jobs / source / "checkpoints/in_progress") == source_before
        assert base.hashes(jobs / parent) == parent_before
