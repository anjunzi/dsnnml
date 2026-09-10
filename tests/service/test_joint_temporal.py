import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.joint_temporal import data_parameters, fit_joint_temporal
from dsnnml.training.temporal_field_artifact import load_temporal_field_model, save_temporal_field
from dsnnml.training.temporal_field_data import load_temporal_field
from tests.service.test_temporal_field_api import wait
from tests.service.test_temporal_field_execution import source


def parameters():
    return {"field_variables": ["pressure"], "point_ids": ["a", "b", "c"], "sequence_length": 3,
            "n_modes": 2, "hidden_dims": [4], "decoder_hidden": 4, "epochs": 2}


def request(artifact):
    return {"name": "joint synthetic", "device": "cpu", "recipe_snapshot": {
        "graph_id": "joint-temporal-v1", "name": "joint temporal", "training_mode": "joint", "output_node": "joint",
        "nodes": [{"node_id": "joint", "component": "JointTemporalField", "kind": "neural_network", "trainable": True,
                   "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": parameters()}], "edges": []},
        "data_bindings": {"joint.training_data": artifact.to_dict()}}


def test_shared_gradient_training_and_artifact_roundtrip(tmp_path):
    data = load_temporal_field(source(tmp_path).local_path(), **data_parameters(parameters()))
    fit = fit_joint_temporal(data, parameters())
    assert all(v > 0 for v in fit.pod_report["joint"]["parameter_update_l2"].values())
    assert not list(fit.model.pod.parameters())
    digest = save_temporal_field(fit, tmp_path / "joint.pt", node_id="joint", execution_fingerprint="a" * 64)
    restored = load_temporal_field_model(tmp_path / "joint.pt", sha256=digest, node_id="joint", execution_fingerprint="a" * 64)
    history = torch.from_numpy(np.array(data.flat_fields[:3], copy=True)).reshape(1, -1)
    torch.testing.assert_close(fit.model(history), restored.model(history), rtol=0, atol=0)


def test_joint_api_isolated_worker(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        submitted = client.post("/production-orders", json=request(source(tmp_path)))
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        status = wait(client, job)
        assert status["status"] == "succeeded", status
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["mode"] == "joint"
        assert card["training"]["joint"]["optimizer"] == "Adam_shared"
        assert client.get(f"/jobs/{job}/model").status_code == 200
        assert client.get(f"/jobs/{job}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"
        json.dumps(card, allow_nan=False)


@pytest.mark.parametrize("change", [{"epochs": True}, {"decoder_hidden": 10000}, {"lr": 0}, {"unknown": 1}])
def test_invalid_joint_parameters_rejected_before_job(tmp_path, change):
    body = request(source(tmp_path))
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(change)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/production-orders", json=body).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_joint_test_segment_does_not_change_selected_weights(tmp_path):
    path = source(tmp_path).local_path()
    data = load_temporal_field(path, **data_parameters(parameters()))
    first = fit_joint_temporal(data, parameters())
    with np.load(path) as archive:
        times, fields = archive["times"], archive["snapshots"].copy()
    fields[-6:] += .25
    np.savez(path, times=times, snapshots=fields)
    second = fit_joint_temporal(load_temporal_field(path, **data_parameters(parameters())), parameters())
    for name, tensor in first.model.state_dict().items():
        assert torch.equal(tensor, second.model.state_dict()[name]), name
