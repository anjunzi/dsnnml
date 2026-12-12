"""HTTP download rejection with isolated synthetic storage-corruption fixtures.

These records are not training completions or recovery evidence. No production
Run, source model, training process or internal collaborator is patched.
"""

import hashlib
import sys

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="image HTTP qualified only on Linux")


@pytest.mark.parametrize("receipt", [None, [], "damaged", {}])
def test_image_download_rejects_non_object_receipt(tmp_path, receipt):
    payload = b"synthetic download-integrity fixture, not a numerical ONNX model"
    model = tmp_path / "jobs" / "synthetic-image" / "onnx" / "blackbox_step.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(payload)
    repository = ProductionOrderRepository(tmp_path / "jobs")
    repository.upsert_run({"job_id": "synthetic-image", "status": "succeeded",
                           "summary": {"execution_shape": "image_classification_v1", "image_model": receipt}})
    with TestClient(create_app(jobs_dir=tmp_path / "jobs"), raise_server_exceptions=False) as api:
        result = api.get("/jobs/synthetic-image/model")
        assert result.status_code == 409, result.text
        assert result.json()["error"]["code"] == "JOB_ARTIFACTS_INVALID"
        assert result.json()["error"]["retryable"] is False
    assert model.read_bytes() == payload


@pytest.mark.parametrize("fault", ["none", "bytes", "digest", "size", "missing"])
def test_image_download_preserves_exact_byte_identity(tmp_path, fault):
    payload = b"synthetic transport bytes; this is not an ONNX inference test"
    identity = {"file": "model.onnx", "size_bytes": len(payload),
                "checksum": "sha256:" + hashlib.sha256(payload).hexdigest()}
    stored = b"damaged transport bytes" if fault == "bytes" else payload
    if fault == "digest":
        identity["checksum"] = "sha256:" + "0" * 64
    elif fault == "size":
        identity["size_bytes"] += 1
    model = tmp_path / "jobs" / "synthetic-image" / "onnx" / "blackbox_step.onnx"
    model.parent.mkdir(parents=True)
    if fault != "missing":
        model.write_bytes(stored)
    repository = ProductionOrderRepository(tmp_path / "jobs")
    repository.upsert_run({"job_id": "synthetic-image", "status": "succeeded",
                           "summary": {"execution_shape": "image_classification_v1", "image_model": identity}})
    with TestClient(create_app(jobs_dir=tmp_path / "jobs"), raise_server_exceptions=False) as api:
        result = api.get("/jobs/synthetic-image/model")
        if fault == "none":
            assert result.status_code == 200, result.text
            assert result.content == payload
        else:
            assert result.status_code == 409, result.text
            assert result.json()["error"]["code"] == "JOB_ARTIFACTS_INVALID"
            assert result.json()["error"]["retryable"] is False
    if fault == "missing":
        assert not model.exists()
    else:
        assert model.read_bytes() == stored
