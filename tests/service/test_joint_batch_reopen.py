"""Real parent production and same-machine service reopen, not OS hard exit."""

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.joint_execution import execute_joint_temporal
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_temporal import request, source


def inline_runner():
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_temporal))
    return DefaultJobRunner(node_runners=registry)


def submission(client, root, candidate):
    artifact = source(root)
    value = request(artifact)
    params = value["recipe_snapshot"]["nodes"][0]["parameters"]
    params.update(epochs=1 if candidate else 2, batch_size=7, hidden_dims=[4, 3], dropout=.2)
    if not candidate:
        params["checkpoint_interval_batches"] = 1
        value["initialization_policy"] = "fresh"
        return "/production-orders", value, None
    response = client.post("/production-orders", json=value)
    assert response.status_code == 202, response.text
    parent = response.json()["job_id"]
    assert terminal(client.app.state.manager, parent)["status"] == "succeeded"
    with np.load(artifact.local_path()) as arrays:
        times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
    path = root / "new.npz"
    np.savez(path, times=times, snapshots=fields)
    metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
                "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
    new = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata).to_dict()
    old = artifact.to_dict()
    old.update(kind="dataset", metadata={**metadata, "dataset_version": "old-v1"})
    value = dict(artifact=new, reason="Joint batch chain", epochs=2, batch_size=7, device="cpu",
                 joint_checkpoint_interval_batches=1,
                 assessment={"retention_data": old, "adaptation_data": new})
    return f"/jobs/{parent}/candidates", value, parent


@pytest.mark.parametrize("candidate", [False, True])
def test_first_batch_reopen_equals_continuous(tmp_path, monkeypatch, candidate):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        url, value, parent = submission(client, tmp_path, candidate)
        parent_before = file_bytes(jobs / parent) if parent else None
        original = RunCheckpointStore.save
        def fail(self, payload, **kwargs):
            original(self, payload, **kwargs)
            if kwargs.get("completed_batches") == 1:
                raise OSError("test Joint first batch committed")
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source_id = response.json()["job_id"]
            failed = terminal(client.app.state.manager, source_id)
        assert failed["status"] == "failed" and "first batch committed" in failed["error"], failed
        before = file_bytes(jobs / source_id / "checkpoints/in_progress")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        expected = terminal(client.app.state.manager, direct)
        assert expected["status"] == "succeeded", expected.get("error")
        response = client.post(f"/jobs/{source_id}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(client.app.state.manager, target)
        assert actual["status"] == "succeeded", actual.get("error")
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
            assert info["resume_source_job_id"] == source_id and info["checkpoint_interval_batches"] == 1
        def snapshot(job):
            stage, = client.get(f"/jobs/{job}/stages").json()
            return torch.load(stage["artifacts"]["checkpoint"], weights_only=True)
        left, right = snapshot(direct), snapshot(target)
        assert left["history"] == right["history"] and left["pod_report"] == right["pod_report"]
        assert all(torch.equal(v, right["state_dict"][k]) for k, v in left["state_dict"].items())
        if candidate:
            assert actual["summary"]["candidate_assessment"]["datasets"] == expected["summary"]["candidate_assessment"]["datasets"]
            assert file_bytes(jobs / parent) == parent_before
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert file_bytes(jobs / source_id / "checkpoints/in_progress") == before


@pytest.mark.parametrize("candidate_failed", [False, True])
def test_candidate_retrain_first_batch_reopen_matches_fresh_continuous(tmp_path, monkeypatch, candidate_failed):
    """A copied candidate config is ordinary fresh; retry resumes only that order."""
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        manager = client.app.state.manager
        url, value, parent = submission(client, tmp_path, True)

        def fail_owner(**kwargs):
            raise RuntimeError("test candidate owner acceptance failure")

        with monkeypatch.context() as patch:
            if candidate_failed:
                patch.setattr(manager, "_apply_acceptance", fail_owner)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            candidate = response.json()["job_id"]
            info = terminal(manager, candidate)
            assert info["status"] == ("failed" if candidate_failed else "succeeded"), info.get("error")
        source_files = {job: file_bytes(jobs / job) for job in (parent, candidate)}
        candidate_order = manager.require_order_snapshot(candidate)
        assert "assessment" in candidate_order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]
        save = RunCheckpointStore.save

        def fail_first_batch(store, payload, **kwargs):
            save(store, payload, **kwargs)
            if kwargs.get("completed_batches") == 1:
                raise OSError("test fresh Joint first batch committed")

        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail_first_batch)
            response = client.post(f"/jobs/{candidate}/retrain", json={"idempotency_key": "interrupted-fresh"})
            assert response.status_code == 202, response.text
            fresh = response.json()["job_id"]
            failed = terminal(manager, fresh)
        assert failed["status"] == "failed" and "fresh Joint first batch committed" in failed["error"], failed
        order = manager.require_order_snapshot(fresh)
        assert order["initialization_policy"] == "fresh" and order["order_id"] != candidate_order["order_id"]
        assert order["configuration_source"]["job_id"] == candidate
        assert order["configuration_source"]["removed_parent_settings"] == ["joint.incremental"]
        assert "incremental" not in order["recipe_snapshot"]["nodes"][0]["parameters"]
        before = file_bytes(jobs / fresh / "checkpoints/in_progress")
        assert before
    with TestClient(create_app(jobs_dir=jobs)) as client:
        manager = client.app.state.manager
        response = client.post(f"/jobs/{candidate}/retrain", json={"idempotency_key": "continuous-fresh"})
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        expected = terminal(manager, direct)
        assert expected["status"] == "succeeded", expected.get("error")
        response = client.post(f"/jobs/{fresh}/retry", json={"idempotency_key": "resume-first-batch"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(manager, target)
        assert actual["status"] == "succeeded", actual.get("error")
        assert actual["order_id"] == order["order_id"] and actual["attempt"] == 2
        assert actual["source_job_id"] == actual["root_job_id"] == fresh
        assert actual["summary"]["initialization_policy"] == "fresh"
        assert actual["summary"]["configuration_source"] == order["configuration_source"]
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
            assert info["resume_source_job_id"] == fresh and info["checkpoint_interval_batches"] == 1
        assert "candidate_assessment" not in actual["summary"]
        stages = {job: client.get(f"/jobs/{job}/stages").json()[0] for job in (fresh, direct, target)}
        assert stages[direct]["execution_runtime"]["executor"] == "node_process"
        assert stages[target]["execution_runtime"]["executor"] == "node_process"
        assert stages[fresh]["execution_fingerprint"] == stages[target]["execution_fingerprint"]
        assert stages[direct]["execution_fingerprint"] != stages[target]["execution_fingerprint"]
        left, right = [torch.load(stages[job]["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
                       for job in (direct, target)]
        assert left["history"] == right["history"] and left["pod_report"] == right["pod_report"]
        assert set(left["state_dict"]) == set(right["state_dict"])
        assert all(torch.equal(tensor, right["state_dict"][key]) for key, tensor in left["state_dict"].items())
        replay = client.post(f"/jobs/{fresh}/retry", json={"idempotency_key": "resume-first-batch"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == target
        assert file_bytes(jobs / fresh / "checkpoints/in_progress") == before
        assert source_files == {job: file_bytes(jobs / job) for job in (parent, candidate)}
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert client.get(f"/jobs/{target}/model").status_code == 200
