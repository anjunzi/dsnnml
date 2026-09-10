import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from tests.service.test_temporal_field_api import wait


def environment(path):
    np.savez(path, A=np.array([[.9]], dtype=np.float32), B=np.array([[.1]], dtype=np.float32),
        train_initial_states=np.array([[-1.], [1.]], dtype=np.float32),
        validation_initial_states=np.array([[-.8], [.8]], dtype=np.float32),
        test_initial_states=np.array([[-.6], [.6]], dtype=np.float32))
    return ArtifactRef.from_local_file("simulator", path, kind="dataset", format="npz", metadata={"contract_id": "offline-control-v1"})


def request(artifact):
    return {"name": "SAC offline", "recipe_snapshot": {"graph_id": "sac-simulation-v1", "name": "SAC simulator", "training_mode": "staged",
        "output_node": "agent", "nodes": [{"node_id": "agent", "component": "SACAgent", "kind": "neural_network", "trainable": True,
            "input_ports": ["environment"], "output_ports": ["policy"], "parameters": {"episodes": 3, "horizon": 8, "batch_size": 4, "hidden": 8}}],
        "edges": []}, "data_bindings": {"agent.environment": artifact.to_dict()}}


def test_sac_api_policy_and_preflight(tmp_path):
    artifact = environment(tmp_path / "environment.npz")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        preflight = client.post("/datasets/validate", json={"contract_id": "offline-control-v1", "artifact": artifact.to_dict()})
        assert preflight.status_code == 200 and preflight.json()["valid"], preflight.text
        response = client.post("/production-orders", json=request(artifact))
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        status = wait(client, job)
        assert status["status"] == "succeeded", status
        assert status["summary"]["updates"] > 0
        assert status["summary"]["test_used_for_selection"] is False
        assert client.get(f"/jobs/{job}/model").status_code == 200


def test_test_initial_states_do_not_select_policy(tmp_path):
    artifact = environment(tmp_path / "environment.npz")
    data = load_control_environment(artifact.local_path())
    parameters = {"episodes": 2, "horizon": 8, "batch_size": 4, "hidden": 8}
    first, before = fit_sac(data, parameters)
    data["test_initial_states"] *= .5
    second, after = fit_sac(data, parameters)
    assert before["history"] == after["history"]
    assert before["test"] != after["test"]
    for name, tensor in first.state_dict().items():
        assert tensor.equal(second.state_dict()[name])


def test_unsafe_or_overlapping_environment_rejected(tmp_path):
    artifact = environment(tmp_path / "environment.npz")
    data = load_control_environment(artifact.local_path())
    data["test_initial_states"] = data["train_initial_states"].copy()
    np.savez(tmp_path / "bad.npz", **data)
    with pytest.raises(ValueError, match="disjoint"):
        load_control_environment(tmp_path / "bad.npz")


def test_duplicate_archive_member_rejected(tmp_path):
    import zipfile
    artifact = environment(tmp_path / "environment.npz")
    with zipfile.ZipFile(artifact.local_path(), "a") as archive:
        content = archive.read("A.npy")
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr("A.npy", content)
    with pytest.raises(ValueError, match="unique"):
        load_control_environment(artifact.local_path(verify_checksum=False))


def test_sac_cancellation_during_training(tmp_path):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    data = load_control_environment(environment(tmp_path / "environment.npz").local_path())
    token = CancellationToken()
    def check(point):
        if point == "sac_train_step":
            token.request("test stop")
        token.raise_if_requested(point)
    with pytest.raises(CancellationRequested):
        fit_sac(data, {"episodes": 2, "horizon": 8, "batch_size": 4, "hidden": 8}, check=check)
