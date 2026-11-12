"""Flat registration requires explicit public layout, never internal flags."""

import hashlib

import onnx  # noqa: F401 -- Windows native import ordering
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_training_probe import dataset


@pytest.mark.parametrize("mode", ["identity_preserve_source_semantics", "fixed_source_constants"])
def test_flat_source_is_rejected_without_registering_or_training(tmp_path, mode):
    parameters, _, raw = flattened_source(tmp_path)
    data, probe = dataset(tmp_path, parameters)
    body = {"source_path": str(tmp_path / "flattened.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": probe, "run_training_probe": True, "normalization": mode}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 422 and response.json()["error"]["code"] == "ONNX_CNN_MAPPING_UNSUPPORTED"
        response = client.post("/onnx-initializations", json={**body, "flattened_input": True})
        assert response.status_code == 422 and response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not list((tmp_path / "jobs/.onnx-initializations").glob("oni-*"))
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data
