"""Completed step-mode SAC runs recover consecutive delivery failures."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.sac_candidate_fault import install as candidate_fault
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_cnn_temporal_source import files
from tests.service.test_sac_step_reopen import submission, terminal


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("candidate", [False, True])
def test_two_delivery_failures_then_reopen(tmp_path, monkeypatch, family, candidate):
    jobs = tmp_path / "jobs"
    control = tmp_path / "node-fault.json"
    configure(control)
    snapshots = {}

    def progress(job):
        root = jobs / job / "checkpoints/in_progress"
        manifest = json.loads(next(root.glob("*-resume.json")).read_text())
        return torch.load(root / manifest["checkpoint_file"], weights_only=True)["sac_state"]

    with TestClient(create_app(jobs_dir=jobs, runner=None if candidate else supervised_runner(control))) as client:
        url, value, parent = submission(client, tmp_path, family, candidate)
        parent_before = files(jobs / parent) if parent else None
        with monkeypatch.context() as patch:
            failure = dict(mode="native", names=["policy.pt"], message="test SAC native delivery failed")
            configure(control, **failure)
            if candidate:
                armed = candidate_fault(patch, jobs, control)
            for attempt in range(2):
                response = client.post(url, json=value)
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                actual = terminal(client, source)
                assert actual["status"] == "failed" and "native delivery failed" in actual["error"], actual
                if candidate:
                    assert source in armed
                    assert json.loads((tmp_path / ("sac-fault-" + source + ".json")).read_text()).get("forbid_updates", False) is bool(attempt)
                assert client.get(f"/jobs/{source}/model").status_code == 409
                saved = progress(source)
                assert saved["completed_episode"] == 2 and saved["completed_steps"] == 0
                assert saved["step_progress"] is None and len(saved["history"]) == 2
                snapshots[source] = files(jobs / source)
                if attempt == 0:
                    expected = saved
                    configure(control, **failure, forbid_updates=True)
                else:
                    assert saved["history"] == expected["history"]
                    assert all(torch.equal(v, saved["best_state_dict"][k]) for k, v in expected["best_state_dict"].items())
                url, value = f"/jobs/{source}/retry", {"idempotency_key": f"delivery-retry-{attempt}"}
    configure(control, forbid_updates=True)
    if candidate:
        final_armed = candidate_fault(monkeypatch, jobs, control)
    with TestClient(create_app(jobs_dir=jobs, runner=None if candidate else supervised_runner(control))) as client:
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(client, target)
        assert actual["status"] == "succeeded", actual
        if candidate:
            assert final_armed == [target]
            assert json.loads((tmp_path / ("sac-fault-" + target + ".json")).read_text()) == {"forbid_updates": True}
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_episode"] == 2 and info["resumed_from_step"] == 0
            assert info["resume_source_job_id"] == source
        final = torch.load(jobs / target / "sac/policy.pt", weights_only=True)
        assert final["report"]["history"] == expected["history"]
        assert final["report"]["updates"] == expected["updates"]
        assert all(torch.equal(v, final["state_dict"][k]) for k, v in expected["best_state_dict"].items())
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        for job, before in snapshots.items():
            assert files(jobs / job) == before
        if parent:
            assert files(jobs / parent) == parent_before
