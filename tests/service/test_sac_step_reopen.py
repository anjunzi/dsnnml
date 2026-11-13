"""Same-machine reopen recovery compared with a real uninterrupted fit."""

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_cnn_temporal_source import files
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body, fail_first_step


def terminal(client, job):
    status = wait(client, job)
    future = client.app.state.manager._futures.get(job)
    if future is not None:
        future.result(timeout=30)
    return status


def inline(self, registry, request, **kwargs):
    return registry.execute_request(request, **kwargs)


def submission(client, root, family, candidate):
    value, artifact = body(root, family)
    if not candidate:
        value["initialization_policy"] = "fresh"
        return "/production-orders", value, None
    response = client.post("/production-orders", json=value)
    assert response.status_code == 202, response.text
    parent = response.json()["job_id"]
    assert terminal(client, parent)["status"] == "succeeded"
    with np.load(root / "parent.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in arrays:
        if name.endswith("initial_states"):
            arrays[name] *= .7
    np.savez(root / "candidate.npz", **arrays)
    new = ArtifactRef.from_local_file("new", root / "candidate.npz", kind="dataset", format="npz",
                                     metadata=artifact["metadata"]).to_dict()
    value = dict(schema_version="1.0", environment=new, idempotency_key="first",
                 parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    return f"/jobs/{parent}/sac-candidates", value, parent


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("candidate", [False, True])
def test_first_step_reopen_matches_continuous(tmp_path, monkeypatch, family, candidate):
    jobs = tmp_path / "jobs"
    control = tmp_path / "node-fault.json"
    configure(control)
    with TestClient(create_app(jobs_dir=jobs, runner=None if candidate else supervised_runner(control))) as client:
        url, value, parent = submission(client, tmp_path, family, candidate)
        parent_before = files(jobs / parent) if parent else None
        with monkeypatch.context() as patch:
            if candidate:
                # SAC candidates have their separate owner/dispatch lifecycle;
                # retain its internal fault seam rather than borrowing ordinary authority.
                patch.setattr(NodeProcessExecutor, "execute", inline)
                patch.setattr(RunCheckpointStore, "save", fail_first_step(RunCheckpointStore.save))
            else:
                configure(control, mode="batch", message="test SAC first step committed")
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(client, source)
            assert failed["status"] == "failed" and "first step committed" in failed["error"], failed
        source_before = files(jobs / source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        if candidate:
            value["idempotency_key"] = "continuous"
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        expected = terminal(client, direct)
        assert expected["status"] == "succeeded", expected
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "reopened"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(client, target)
        assert actual["status"] == "succeeded", actual
        def snapshot(job):
            assert client.get(f"/jobs/{job}/card").status_code == 200
            return torch.load(jobs / job / "sac/policy.pt", weights_only=True)
        left, right = snapshot(direct), snapshot(target)
        for key in ("history", "updates", "best_episode", "test"):
            assert left["report"][key] == right["report"][key]
        assert all(torch.equal(value, right["state_dict"][key]) for key, value in left["state_dict"].items())
        assert actual["summary"]["resumed_from_episode"] == 0 and actual["summary"]["resumed_from_step"] == 1
        assert actual["summary"]["resume_source_job_id"] == source
        if candidate:
            assert actual["summary"]["paired_assessment"]["cohorts"] == expected["summary"]["paired_assessment"]["cohorts"]
            assert files(jobs / parent) == parent_before
        assert files(jobs / source) == source_before
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert client.get(f"/jobs/{target}/model").status_code == 200
