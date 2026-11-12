"""Joint fresh orders initialize both modules; own CPU retries restore epochs."""

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.joint_execution import execute_joint_temporal
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_joint_temporal import request, source, wait


def test_joint_candidate_default_retrain_removes_only_inheritance_settings():
    import copy
    import json
    from pathlib import Path

    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.candidate_parent import candidate_recipe
    from dsnnml.service.retraining import build_retraining_request
    from dsnnml.service.schemas import IncrementalCandidateSubmit, RetrainRequest

    root = Path(__file__).resolve().parents[2]
    order = json.loads((root / "sample_data/minimal_joint_temporal/production_order.local.json").read_text(encoding="utf-8"))
    order["order_id"] = "joint-candidate-order"
    order["recipe_snapshot"] = candidate_recipe(order, "parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, IncrementalCandidateSubmit(artifact={}, reason="test fresh conversion", device="cpu",
        epochs=2, batch_size=7, joint_checkpoint_interval_batches=1).model_dump())
    before = copy.deepcopy(order)
    value, provenance = build_retraining_request({"job_id": "candidate", "device": "cpu"}, order, RetrainRequest())
    parameters = value.recipe_snapshot["nodes"][0]["parameters"]
    assert "incremental" not in parameters
    expected = copy.deepcopy(before["recipe_snapshot"])
    del expected["nodes"][0]["parameters"]["incremental"]
    assert value.recipe_snapshot == expected
    assert parameters["batch_size"] == 7 and parameters["checkpoint_interval_batches"] == 1
    assert value.initialization_policy == "fresh"
    assert provenance["removed_parent_settings"] == [expected["nodes"][0]["node_id"] + ".incremental"]
    graph = ModelGraph.from_dict(value.recipe_snapshot)
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    explicit, provenance = build_retraining_request({"job_id": "candidate"}, order,
        RetrainRequest(recipe_snapshot=order["recipe_snapshot"]))
    assert explicit.recipe_snapshot == before["recipe_snapshot"]
    assert provenance["removed_parent_settings"] == []
    with pytest.raises(ValueError, match="unsupported JointTemporalField parameter"):
        graph = ModelGraph.from_dict(explicit.recipe_snapshot)
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert order == before


@pytest.mark.parametrize("source_failed", [False, True])
def test_fresh_joint_and_retry_do_not_inherit_weights(tmp_path, monkeypatch, source_failed):
    from dsnnml.models.joint_temporal import JointTemporalField
    from dsnnml.models.reduction import PODReducer
    from dsnnml.training import joint_temporal, temporal_field_artifact

    initial, pod_fits = [], []
    constructor, pod_fit, export = JointTemporalField.__init__, PODReducer.fit, torch.onnx.export
    fail_next = [source_failed]
    recording = [False]
    train = joint_temporal.fit_joint_temporal

    def train_only(*args, **kwargs):
        recording[0] = True
        try:
            return train(*args, **kwargs)
        finally:
            recording[0] = False

    def initialize(model, *args, **kwargs):
        constructor(model, *args, **kwargs)
        if recording[0]:
            initial.append({k: v.detach().clone() for k, v in model.named_parameters()})

    def fit(*args, **kwargs):
        pod_fits.append(True)
        return pod_fit(*args, **kwargs)

    def fail_export(*args, **kwargs):
        if fail_next[0]:
            fail_next[0] = False
            raise RuntimeError("injected joint export failure")
        return export(*args, **kwargs)

    def no_source_weights(*args, **kwargs):
        pytest.fail("fresh joint training must not load an inference snapshot")

    monkeypatch.setattr(JointTemporalField, "__init__", initialize)
    monkeypatch.setattr(joint_temporal, "fit_joint_temporal", train_only)
    monkeypatch.setattr(PODReducer, "fit", fit)
    monkeypatch.setattr(torch.onnx, "export", fail_export)
    monkeypatch.setattr(temporal_field_artifact, "load_temporal_field_model", no_source_weights)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_temporal))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))) as client:
        response = client.post("/production-orders", json=request(source(tmp_path)))
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert wait(client, parent)["status"] == ("failed" if source_failed else "succeeded")
        before = {p: p.read_bytes() for p in (tmp_path / "jobs" / parent).rglob("*") if p.is_file()}
        fail_next[0] = True
        response = client.post(f"/jobs/{parent}/retrain", json={"idempotency_key": "fresh-joint"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        assert wait(client, fresh)["status"] == "failed"
        replay = client.post(f"/jobs/{parent}/retrain", json={"idempotency_key": "fresh-joint"})
        assert replay.json()["job_id"] == fresh and replay.json()["idempotent_replay"]
        response = client.post(f"/jobs/{fresh}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        info = wait(client, retry)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["configuration_source"]["job_id"] == parent
        assert info["summary"]["initialization_policy"] == "fresh"
        card = client.get(f"/jobs/{retry}/card").json()
        assert card["training"]["resume_supported"] is True
        assert card["training"]["resumed_from_epoch"] == 2
        assert card["training"]["resume_source_job_id"] == fresh
        assert card["training"]["joint"]["optimizer"] == "Adam_shared"
        assert all(v > 0 for v in card["training"]["joint"]["parameter_update_l2"].values())
        stages = [client.get(f"/jobs/{job}/stages").json()[0] for job in (parent, fresh, retry)]
        assert stages[0]["execution_fingerprint"] != stages[1]["execution_fingerprint"]
        assert stages[1]["execution_fingerprint"] == stages[2]["execution_fingerprint"]
        assert len(pod_fits) == 2 and len(initial) == 3  # Retry restores POD and reconstructs seeded initial reference.
        for state in initial:
            assert torch.count_nonzero(state["residual_decoder.2.weight"]) == 0
            assert torch.count_nonzero(state["residual_decoder.2.bias"]) == 0
            for key, value in state.items():
                assert torch.equal(value, initial[0][key])
        assert before == {p: p.read_bytes() for p in (tmp_path / "jobs" / parent).rglob("*") if p.is_file()}


@pytest.mark.parametrize("candidate_failed", [False, True])
def test_candidate_configuration_retrain_initializes_fresh_and_retries_only_itself(tmp_path, monkeypatch, candidate_failed):
    import numpy as np

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.models.joint_temporal import JointTemporalField
    from dsnnml.models.reduction import PODReducer
    from dsnnml.service import joint_candidate_execution
    from dsnnml.training import joint_temporal, temporal_field_artifact
    from tests.service.test_joint_parent import file_bytes

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_temporal))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        manager = app.state.manager
        artifact = source(tmp_path)
        response = client.post("/production-orders", json=request(artifact))
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert wait(client, parent)["status"] == "succeeded"
        with np.load(artifact.local_path()) as arrays:
            times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
        path = tmp_path / "candidate-data.npz"
        np.savez(path, times=times, snapshots=fields)
        metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
                    "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
        new = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata)

        def fail_candidate(*args, **kwargs):
            raise RuntimeError("injected candidate delivery failure")

        with monkeypatch.context() as patch:
            if candidate_failed:
                patch.setattr(joint_candidate_execution, "_deliver", fail_candidate)
            response = client.post(f"/jobs/{parent}/candidates", json={
                "artifact": new.to_dict(), "reason": "candidate fresh source", "device": "cpu",
                "epochs": 2, "batch_size": 7, "seed": 23, "joint_checkpoint_interval_batches": 1,
            })
            assert response.status_code == 202, response.text
            candidate = response.json()["job_id"]
            assert wait(client, candidate)["status"] == ("failed" if candidate_failed else "succeeded")
        before = {job: file_bytes(manager._job_dir(job)) for job in (parent, candidate)}
        candidate_order = manager.require_order_snapshot(candidate)
        run_count = len(manager._orders.list_runs())
        rejected = client.post(f"/jobs/{candidate}/retrain", json={"recipe_snapshot": candidate_order["recipe_snapshot"]})
        assert rejected.status_code == 422, rejected.text
        assert len(manager._orders.list_runs()) == run_count

        initial, pod_fits, resumes = [], [], []
        constructor, pod_fit = JointTemporalField.__init__, PODReducer.fit
        train, export = joint_temporal.fit_joint_temporal, torch.onnx.export
        recording, fail_next = [False], [True]

        def train_only(*args, **kwargs):
            resumes.append(kwargs.get("resume"))
            recording[0] = True
            try:
                return train(*args, **kwargs)
            finally:
                recording[0] = False

        def initialize(model, *args, **kwargs):
            constructor(model, *args, **kwargs)
            if recording[0]:
                initial.append({k: v.detach().clone() for k, v in model.named_parameters()})

        def fit(*args, **kwargs):
            pod_fits.append(True)
            return pod_fit(*args, **kwargs)

        def fail_export(*args, **kwargs):
            if fail_next[0]:
                fail_next[0] = False
                raise RuntimeError("injected fresh export failure")
            return export(*args, **kwargs)

        def no_inheritance(*args, **kwargs):
            pytest.fail("configuration retraining must not load source weights or execute a candidate")

        monkeypatch.setattr(joint_temporal, "fit_joint_temporal", train_only)
        monkeypatch.setattr(JointTemporalField, "__init__", initialize)
        monkeypatch.setattr(PODReducer, "fit", fit)
        monkeypatch.setattr(torch.onnx, "export", fail_export)
        monkeypatch.setattr(temporal_field_artifact, "load_temporal_field_model", no_inheritance)
        monkeypatch.setattr(joint_candidate_execution, "execute_joint_candidate", no_inheritance)
        body = {"idempotency_key": "fresh-from-candidate"}
        response = client.post(f"/jobs/{candidate}/retrain", json=body)
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        info = wait(client, fresh)
        assert info["status"] == "failed" and "injected fresh export failure" in info["error"]
        assert info["root_job_id"] == fresh and info["source_job_id"] == ""
        order = manager.require_order_snapshot(fresh)
        assert order["order_id"] != candidate_order["order_id"]
        params = order["recipe_snapshot"]["nodes"][0]["parameters"]
        assert "incremental" not in params and params["seed"] == 23
        assert params["batch_size"] == 7 and params["checkpoint_interval_batches"] == 1
        assert order["data_bindings"] == candidate_order["data_bindings"]
        assert order["configuration_source"]["job_id"] == candidate
        assert order["configuration_source"]["removed_parent_settings"] == ["joint.incremental"]
        replay = client.post(f"/jobs/{candidate}/retrain", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == fresh
        assert client.post(f"/jobs/{candidate}/retrain", json={**body, "name": "changed"}).status_code == 409
        monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("final epoch updated again"))
        response = client.post(f"/jobs/{fresh}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        info = wait(client, retry)
        assert info["status"] == "succeeded", info.get("error")
        assert info["source_job_id"] == info["root_job_id"] == fresh
        assert info["order_id"] == order["order_id"] and info["attempt"] == 2
        assert info["summary"]["initialization_policy"] == "fresh"
        assert info["summary"]["configuration_source"] == order["configuration_source"]
        card = client.get(f"/jobs/{retry}/card").json()
        assert card["training"]["resumed_from_epoch"] == 2
        assert card["training"]["resume_source_job_id"] == fresh
        assert len(pod_fits) == 1 and len(initial) == 2
        assert resumes[0] is None and resumes[1] is not None
        for state in initial:
            assert torch.count_nonzero(state["residual_decoder.2.weight"]) == 0
            assert torch.count_nonzero(state["residual_decoder.2.bias"]) == 0
            for key, value in state.items():
                assert torch.equal(value, initial[0][key])
        assert before == {job: file_bytes(manager._job_dir(job)) for job in (parent, candidate)}
        assert manager.require_order_snapshot(candidate) == candidate_order


@pytest.mark.parametrize("candidate_failed,interval", [(False, 0), (True, 1)])
def test_default_node_process_candidate_fresh_and_owned_final_recovery(tmp_path, monkeypatch, candidate_failed, interval):
    import numpy as np

    from dsnnml.domain.artifacts import ArtifactRef
    from tests.service.test_joint_parent import file_bytes
    from tests.training.test_joint_candidate import same_state

    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        artifact = source(tmp_path)
        response = client.post("/production-orders", json=request(artifact))
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert wait(client, parent)["status"] == "succeeded"
        with np.load(artifact.local_path()) as arrays:
            times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
        path = tmp_path / "next-data.npz"
        np.savez(path, times=times, snapshots=fields)
        metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "next-v1",
                    "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
        new = ArtifactRef.from_local_file("next", path, kind="dataset", format="npz", metadata=metadata)

        def fail_owner(**kwargs):
            raise RuntimeError("injected owner acceptance failure after worker delivery")

        with monkeypatch.context() as patch:
            if candidate_failed:
                patch.setattr(manager, "_apply_acceptance", fail_owner)
            response = client.post(f"/jobs/{parent}/candidates", json={
                "artifact": new.to_dict(), "reason": "spawn fresh source", "device": "cpu",
                "epochs": 2, "batch_size": 7, "seed": 23, "joint_checkpoint_interval_batches": interval,
            })
            assert response.status_code == 202, response.text
            candidate = response.json()["job_id"]
            info = wait(client, candidate)
            assert info["status"] == ("failed" if candidate_failed else "succeeded"), info.get("error")
            if candidate_failed:
                assert "injected owner acceptance failure" in info["error"]
        sources = {job: file_bytes(manager._job_dir(job)) for job in (parent, candidate)}
        body = {"idempotency_key": "default-spawn-fresh"}
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_apply_acceptance", fail_owner)
            response = client.post(f"/jobs/{candidate}/retrain", json=body)
            assert response.status_code == 202, response.text
            fresh = response.json()["job_id"]
            info = wait(client, fresh)
            assert info["status"] == "failed" and "injected owner acceptance failure" in info["error"]
        fresh_stage, = client.get(f"/jobs/{fresh}/stages").json()
        expected = torch.load(fresh_stage["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
        own_progress = file_bytes(manager._job_dir(fresh) / "checkpoints/in_progress")
        assert own_progress
        order = manager.require_order_snapshot(fresh)
        assert order["initialization_policy"] == "fresh"
        assert order["configuration_source"]["job_id"] == candidate
        assert order["configuration_source"]["removed_parent_settings"] == ["joint.incremental"]
        assert "incremental" not in order["recipe_snapshot"]["nodes"][0]["parameters"]
        response = client.post(f"/jobs/{fresh}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        done = wait(client, retry)
        assert done["status"] == "succeeded", done.get("error")
        assert done["source_job_id"] == done["root_job_id"] == fresh
        assert done["order_id"] == order["order_id"] and done["attempt"] == 2
        assert done["summary"]["configuration_source"] == order["configuration_source"]
        card = client.get(f"/jobs/{retry}/card").json()
        assert card["training"]["resume_source_job_id"] == fresh
        assert card["training"]["resumed_from_epoch"] == 2
        assert card["training"]["checkpoint_interval_batches"] == interval
        stages = {job: client.get(f"/jobs/{job}/stages").json()[0] for job in (parent, candidate, fresh, retry)}
        assert all(stage["execution_runtime"]["executor"] == "node_process" for stage in stages.values())
        assert stages[fresh]["execution_fingerprint"] == stages[retry]["execution_fingerprint"]
        assert stages[candidate]["execution_fingerprint"] != stages[fresh]["execution_fingerprint"]
        actual = torch.load(stages[retry]["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
        same_state(expected["state_dict"], actual["state_dict"])
        assert actual["history"] == expected["history"] and actual["pod_report"] == expected["pod_report"]
        assert own_progress == file_bytes(manager._job_dir(fresh) / "checkpoints/in_progress")
        assert sources == {job: file_bytes(manager._job_dir(job)) for job in (parent, candidate)}
        assert client.get(f"/jobs/{retry}/model").status_code == 200
