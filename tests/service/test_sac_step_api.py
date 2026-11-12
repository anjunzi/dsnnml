"""Public full-step admission and direct retry, tiny CPU simulations only."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.sac_execution import execute_sac
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_preset_retraining import preset
from tests.service.test_sac_simulation import environment, wait


def body(root, family):
    artifact = environment(root / "parent.npz").to_dict()
    semantics = declaration()
    semantics["state_variables"] = semantics["state_variables"][:1]
    artifact["metadata"]["control_semantics"] = semantics
    request = (preset if family == "preset" else custom_request)(ArtifactRef.from_value(artifact))
    request["requested_delivery_format"] = "onnx"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_steps"] = 1
    return request, artifact


def fail_first_step(original):
    def fail(store, payload, **kwargs):
        result = original(store, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test SAC first step committed")
        return result
    return fail


def assert_restored(client, target, source):
    info = wait(client, target)
    assert info["status"] == "succeeded", info
    card = client.get(f"/jobs/{target}/card")
    assert card.status_code == 200, card.text
    for value in (info["summary"], card.json()["training"]):
        assert value["resumed_from_episode"] == 0 and value["resumed_from_step"] == 1
        assert value["resume_source_job_id"] == source and value["checkpoint_interval_steps"] == 1
        assert value["recovery_granularity"] == "completed_step"
    assert client.get(f"/jobs/{target}/model").status_code == 200
    return info


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_ordinary_first_step_http(tmp_path, monkeypatch, family):
    request, _ = body(tmp_path, family)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))) as client:
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail_first_step(RunCheckpointStore.save))
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert wait(client, source)["status"] == "failed"
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        assert_restored(client, response.json()["job_id"], source)


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_step_parent_and_candidate_first_step_http(tmp_path, monkeypatch, family):
    from dsnnml.service.node_worker import NodeProcessExecutor

    request, artifact = body(tmp_path, family)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert wait(client, parent)["status"] == "succeeded"
        with np.load(tmp_path / "parent.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        for name in arrays:
            if name.endswith("initial_states"):
                arrays[name] *= .7
        np.savez(tmp_path / "new.npz", **arrays)
        new = ArtifactRef.from_local_file("new", tmp_path / "new.npz", kind="dataset", format="npz",
                                         metadata=artifact["metadata"]).to_dict()
        candidate = dict(schema_version="1.0", environment=new,
                         parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
        preview = client.post(f"/jobs/{parent}/sac-candidates/validate", json=candidate)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        # Only the first candidate worker is inline for deterministic failure;
        # authority/dispatch/observer stay real, retry uses the default process.
        with monkeypatch.context() as patch:
            patch.setattr(NodeProcessExecutor, "execute", lambda self, registry, request, **kw:
                          registry.execute_request(request, **kw))
            patch.setattr(RunCheckpointStore, "save", fail_first_step(RunCheckpointStore.save))
            response = client.post(f"/jobs/{parent}/sac-candidates", json={**candidate, "idempotency_key": "first"})
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = wait(client, source)
            assert failed["status"] == "failed" and "first step committed" in failed["error"], failed
        retry = dict(idempotency_key="owned-retry")
        preview = client.post(f"/jobs/{source}/retry/validate", json=retry)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post(f"/jobs/{source}/retry", json=retry)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        info = assert_restored(client, target, source)
        assert info["summary"]["paired_assessment"]["parent_job_id"] == parent
        # Completed step-trained candidates must still qualify as direct parents.
        from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
        from dsnnml.service.sac_parent_numerical import inspect_sac_parent_numerical

        manager = client.app.state.manager
        observed = inspect_sac_parent_files(manager._orders, manager.jobs_dir, target)
        result = inspect_sac_parent_numerical(manager._job_dir(target), manager.require_order_snapshot(target), observed)
        assert result["numerical_status"] == "verified"
