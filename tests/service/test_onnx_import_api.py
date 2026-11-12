"""Public controlled import: register, submit, observe and download with CPU data."""

import hashlib

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_initialization_preview import setup_order
from tests.training.test_onnx_cnn_mapping import export, target
from tests.training.test_onnx_training_probe import dataset


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_http_register_and_train_controlled_cnn(tmp_path, dimension):
    parameters = target(dimension, batch_norm=True)
    _, raw = export(tmp_path, parameters)
    _, probe = dataset(tmp_path, parameters)
    body = {"source_path": str(tmp_path / "input.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True}
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        assert not registered["training_ready"]
        assert registered["normalization"] == "identity_preserve_source_semantics"
        assert registered["normalization_sha256"] is None and registered["loss"] == "raw_output_mse"
        assert client.get("/jobs").json()["jobs"] == []
        lookup = client.get("/onnx-initializations/" + registered["artifact"]["artifact_id"])
        assert lookup.status_code == 200 and lookup.json() == registered
        profile, order, _ = setup_order(tmp_path, (b"unused", {}, parameters))
        recipe = profile.graph.to_dict()
        recipe["nodes"][0]["parameters"].update(epochs=1, batch_size=2, lr=.001, seed=17)
        order["initialization_source"]["artifact"] = registered["artifact"]
        order.update(name="Public ONNX import", recipe_snapshot=recipe,
                     data_bindings={"cnn.training_data": probe["training_data"]}, idempotency_key="import-once")
        capability = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert "import_onnx" in capability["training_capabilities"]["modes"][0]["initialization_policies"]
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        completed = _wait(client, run_id)
        assert completed["status"] == "succeeded", completed.get("error")
        assert completed["summary"]["initialization_policy"] == "import_onnx"
        card = client.get("/jobs/" + run_id + "/card").json()
        assert card["training"]["initialization"]["normalization"] == "identity_preserve_source_semantics"
        assert client.get("/jobs/" + run_id + "/model").status_code == 200
        repeat = client.post("/production-orders", json=order)
        assert repeat.status_code == 202 and repeat.json()["job_id"] == run_id


@pytest.mark.parametrize("acknowledge", [None, False, 1, "true"])
def test_probe_requires_explicit_boolean_authorization(tmp_path, acknowledge):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        body = {"source_path": str(tmp_path / "not-read.onnx"), "source_sha256": "0" * 64,
                "target": {}, "training_probe": {}}
        if acknowledge is not None:
            body["run_training_probe"] = acknowledge
        assert client.post("/onnx-initializations", json=body).status_code == 422
        assert not (tmp_path / "jobs/.onnx-initializations").exists()


def test_errors_and_openapi_are_explicit(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        body = {"source_path": "https://example.invalid/source.onnx", "source_sha256": "0" * 64,
                "target": {}, "training_probe": {}, "run_training_probe": True}
        rejected = client.post("/onnx-initializations", json=body)
        assert rejected.status_code == 422 and rejected.json()["error"]["code"] == "ONNX_SOURCE_INVALID"
        assert client.get("/onnx-initializations/oni-" + "0" * 32).status_code == 404
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        assert all(value.get("description") for value in schema["OnnxInitializationCreate"]["properties"].values())
        assert "import_onnx" in schema["ProductionOrderSubmit"]["properties"]["initialization_policy"]["enum"]


def test_busy_registration_is_retryable_and_does_not_publish(tmp_path, monkeypatch):
    from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
    from dsnnml.training.onnx_import import OnnxImportError

    def busy(*args, **kwargs):
        raise OnnxImportError("ONNX_PREVIEW_BUSY", "已有预检运行")
    monkeypatch.setattr(OnnxInitializationStore, "create", busy)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        response = client.post("/onnx-initializations", json={"source_path": str(tmp_path / "source.onnx"),
            "source_sha256": "0" * 64, "target": {}, "training_probe": {}, "run_training_probe": True})
        assert response.status_code == 503 and response.json()["error"]["retryable"] is True
        assert not (tmp_path / "jobs/.onnx-initializations").exists()


def test_normalized_wrapper_requires_explicit_public_mode_not_internal_flag(tmp_path):
    from tests.training.test_onnx_cnn_normalization import normalized_source

    parameters, _, raw = normalized_source(tmp_path)
    _, probe = dataset(tmp_path, parameters)
    body = {"source_path": str(tmp_path / "normalized.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        rejected = client.post("/onnx-initializations", json=body)
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["error"]["code"] == "ONNX_CNN_MAPPING_UNSUPPORTED"
        assert client.get("/jobs").json()["jobs"] == []
        # This Python-only opt-in is deliberately not a public request field.
        rejected = client.post("/onnx-initializations", json={**body, "normalization_wrapper": True})
        assert rejected.status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        assert not list((tmp_path / "jobs/.onnx-initializations").glob("oni-*"))
    assert (tmp_path / "normalized.onnx").read_bytes() == raw
