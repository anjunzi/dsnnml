"""Explicit flat source registration through public HTTP, never implicit reshape."""

import copy
import hashlib
import json

import onnx  # noqa: F401 -- Windows native import ordering
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.onnx_cnn_mapping import _digest
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_normalized_api import production_body
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_training_probe import dataset

FLAT = "onnx-cnn-flat-normalized-initialization-v1"


def registration_body(tmp_path, dimension=2):
    parameters, _, raw = flattened_source(tmp_path, dimension, batch_norm=True)
    _, probe = dataset(tmp_path, parameters)
    return {"source_path": str(tmp_path / "flattened.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True,
            "normalization": "fixed_source_constants", "source_input_layout": "flat_channel_first_c_order"}


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_public_flat_registration_train_and_download(tmp_path, dimension):
    body = registration_body(tmp_path, dimension)
    originals = {name: (tmp_path / name).read_bytes() for name in ("flattened.onnx", "data.npz")}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        assert registered["artifact"]["metadata"]["contract_id"] == FLAT
        layout = registered["input_layout"]
        assert layout["policy"] == "flat_channel_first_c_order"
        assert layout["grid_shape"] == [2] + [4] * dimension
        assert layout["flat_width"] == {1: 8, 2: 32, 3: 128}[dimension]
        assert layout["reshape_shape"] == [-1, 2] + [4] * dimension
        assert registered["input_layout_sha256"] == _digest(layout)
        assert registered["normalization_sha256"] and registered["loss"] == "source_normalized_output_mse"
        assert not registered["training_ready"]
        assert client.get("/onnx-initializations/" + registered["artifact"]["artifact_id"]).json() == registered
        assert client.get("/jobs").json()["jobs"] == []
        order = production_body(tmp_path, registered, body)
        order["initialization_source"]["contract"] = FLAT
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        completed = _wait(client, run_id)
        assert completed["status"] == "succeeded", completed.get("error")
        identity = client.get("/jobs/" + run_id + "/card").json()["training"]["initialization"]
        assert identity["input_layout"] == layout
        assert identity["input_layout_sha256"] == registered["input_layout_sha256"]
        assert identity["normalization_sha256"] == registered["normalization_sha256"]
        assert client.get("/jobs/" + run_id + "/model").status_code == 200
        for name, raw in originals.items():
            assert (tmp_path / name).read_bytes() == raw


@pytest.mark.parametrize("layout", [None, True, 1, "flat", "Flat_channel_first_c_order", {}, []])
def test_unknown_layout_is_rejected_before_source_access(tmp_path, layout):
    body = {"source_path": str(tmp_path / "not-read.onnx"), "source_sha256": "0" * 64,
            "target": {}, "training_probe": {}, "run_training_probe": True,
            "normalization": "fixed_source_constants", "source_input_layout": layout}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not (tmp_path / "jobs/.onnx-initializations").exists()


def test_flat_layout_requires_fixed_mode_and_rejects_readonly_client_values(tmp_path):
    body = {"source_path": str(tmp_path / "not-read.onnx"), "source_sha256": "0" * 64,
            "target": {}, "training_probe": {}, "run_training_probe": True,
            "source_input_layout": "flat_channel_first_c_order"}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        for change in ({}, {"normalization": "identity_preserve_source_semantics"}, *[
                {"normalization": "fixed_source_constants", field: "client-claim"}
                for field in ("input_layout", "input_layout_sha256", "input_mean", "normalization_sha256", "loss")]):
            response = client.post("/onnx-initializations", json={**body, **change})
            assert response.status_code == 422 and response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not (tmp_path / "jobs/.onnx-initializations").exists()


def test_flat_selection_does_not_reinterpret_a_grid_source(tmp_path):
    from tests.service.test_onnx_normalized_api import registration_body as grid_body

    body = grid_body(tmp_path)
    body["source_input_layout"] = "flat_channel_first_c_order"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == "ONNX_CNN_MAPPING_UNSUPPORTED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not list((tmp_path / "jobs/.onnx-initializations").glob("oni-*"))


def test_flat_order_rejects_wrong_contract_mode_artifact_and_extra_layout(tmp_path):
    body = registration_body(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        order = production_body(tmp_path, registered, body)
        order["initialization_source"]["contract"] = FLAT
        for field, value in (("contract", "onnx-cnn-normalized-initialization-v1"),
                             ("normalization", "identity_preserve_source_semantics"),
                             ("source_input_layout", "flat_channel_first_c_order"),
                             ("input_layout", registered["input_layout"])):
            changed = copy.deepcopy(order)
            changed["initialization_source"][field] = value
            rejected = client.post("/production-orders", json=changed)
            assert rejected.status_code == 422, rejected.text
        changed = copy.deepcopy(order)
        changed["initialization_source"]["artifact"]["version"] = "substituted"
        assert client.post("/production-orders", json=changed).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/onnx-initializations/" + registered["artifact"]["artifact_id"]).json() == registered


def test_get_refuses_malformed_readonly_layout_with_rehashed_record(tmp_path):
    body = registration_body(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        identifier = registered["artifact"]["artifact_id"]
        path = jobs / ".onnx-initializations" / identifier / "record.json"
        original = path.read_bytes()
        for layout in ({**registered["input_layout"], "grid_shape": [2., 4., 4.]},
                       {**registered["input_layout"], "allowzero": False},
                       {**registered["input_layout"], "flat_width": 33}):
            record = json.loads(original)
            record.update(input_layout=layout, input_layout_sha256=_digest(layout))
            try:
                path.write_text(json.dumps(record), encoding="utf-8")
                rejected = client.get("/onnx-initializations/" + identifier)
                assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "ONNX_INITIALIZATION_INVALID"
            finally:
                path.write_bytes(original)
        assert client.get("/onnx-initializations/" + identifier).json() == registered
        assert client.get("/jobs").json()["jobs"] == []
