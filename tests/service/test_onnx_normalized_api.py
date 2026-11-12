"""Public fixed-source-normalization registration and training contracts."""

import copy
import hashlib

import onnx  # noqa: F401 -- Windows native import ordering
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_normalized_execution import normalized_order
from tests.training.test_onnx_cnn_normalization import normalized_source
from tests.training.test_onnx_training_probe import dataset


def registration_body(tmp_path, dimension=2):
    parameters, _, raw = normalized_source(tmp_path, dimension, batch_norm=True)
    _, probe = dataset(tmp_path, parameters)
    body = {"source_path": str(tmp_path / "normalized.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True,
            "normalization": "fixed_source_constants"}
    return body


def production_body(tmp_path, registered, body, epochs=1):
    profile, order, _ = normalized_order(tmp_path, registered["target"])
    recipe = profile.graph.to_dict()
    recipe["nodes"][0]["parameters"].update(epochs=epochs, batch_size=2, lr=.001, seed=17)
    order["initialization_source"]["artifact"] = registered["artifact"]
    order.update(name="Fixed source statistics", recipe_snapshot=recipe,
                 data_bindings={"cnn.training_data": body["training_probe"]["training_data"]})
    return order


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_public_register_train_and_download_keep_fixed_source_statistics(tmp_path, dimension):
    body = registration_body(tmp_path, dimension)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        assert registered["normalization"] == "fixed_source_constants"
        assert registered["normalization_sha256"] and registered["loss"] == "source_normalized_output_mse"
        assert not registered["training_ready"]
        assert client.get("/onnx-initializations/" + registered["artifact"]["artifact_id"]).json() == registered
        assert client.get("/jobs").json()["jobs"] == []
        order = production_body(tmp_path, registered, body)
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        completed = _wait(client, run_id)
        assert completed["status"] == "succeeded", completed.get("error")
        card = client.get("/jobs/" + run_id + "/card").json()
        identity = card["training"]["initialization"]
        assert identity["normalization_sha256"] == registered["normalization_sha256"]
        assert identity["loss"] == registered["loss"]
        assert client.get("/jobs/" + run_id + "/model").status_code == 200


@pytest.mark.parametrize("mode", [None, True, "fit_dataset", "fixed_source_constant"])
def test_registration_rejects_unknown_or_non_string_modes_before_reading_source(tmp_path, mode):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = {"source_path": str(tmp_path / "not-read.onnx"), "source_sha256": "0" * 64,
                "target": {}, "training_probe": {}, "run_training_probe": True, "normalization": mode}
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not (tmp_path / "jobs/.onnx-initializations").exists()


def test_fixed_registration_cannot_accept_raw_graph_or_client_statistics(tmp_path):
    from tests.training.test_onnx_cnn_mapping import export, target

    parameters = target()
    _, raw = export(tmp_path, parameters)
    _, probe = dataset(tmp_path, parameters)
    body = {"source_path": str(tmp_path / "input.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True,
            "normalization": "fixed_source_constants"}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        rejected = client.post("/onnx-initializations", json=body)
        assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "ONNX_CNN_MAPPING_UNSUPPORTED"
        for extra in ("input_mean", "normalization_sha256", "loss"):
            rejected = client.post("/onnx-initializations", json={**body, extra: "client-claim"})
            assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not list((tmp_path / "jobs/.onnx-initializations").glob("oni-*"))
    assert (tmp_path / "input.onnx").read_bytes() == raw


def test_public_order_rejects_contract_mode_and_registration_substitution(tmp_path):
    body = registration_body(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        order = production_body(tmp_path, registered, body)
        for field, value in (("contract", "onnx-cnn-initialization-v1"),
                             ("normalization", "identity_preserve_source_semantics")):
            changed = copy.deepcopy(order)
            changed["initialization_source"][field] = value
            rejected = client.post("/production-orders", json=changed)
            assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        changed = copy.deepcopy(order)
        changed["initialization_source"]["artifact"]["version"] = "substituted"
        rejected = client.post("/production-orders", json=changed)
        assert rejected.status_code == 422, rejected.text
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/onnx-initializations/" + registered["artifact"]["artifact_id"]).json() == registered
