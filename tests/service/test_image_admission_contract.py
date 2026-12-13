"""Valid synthetic input must not mask the restricted image admission contract."""

import hashlib
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.verify_cifar100_production import order_for

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="image HTTP admission qualified on Linux")


@pytest.fixture
def image_order(tmp_path):
    path = tmp_path / "synthetic.npz"
    np.savez_compressed(
        path,
        images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
        source_indices=np.arange(1000, dtype=np.int32),
        split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100),
    )
    original = path.read_bytes()
    order = order_for(path, "sha256:" + hashlib.sha256(original).hexdigest())
    order["name"] = "Synthetic image admission only"
    order["data_bindings"]["image.training_data"]["artifact_id"] = "synthetic-image-admission-v1"
    yield order
    assert path.read_bytes() == original


def test_valid_image_preflight_is_ready_without_creating_an_order_or_run(tmp_path, image_order):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        response = api.post("/production-orders/validate", json=image_order)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["submission_ready"], report
        assert report["shape_validation"]["status"] == "passed"
        assert api.get("/production-orders").json()["orders"] == []
        assert api.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("fault,expected", [
    ("auto", "INVALID_COMPUTE_DEVICE"),
    ("cuda:9999", "COMPUTE_DEVICE_UNAVAILABLE"),
    ("runtime_policy", "initialization_policy"),
    ("simplify", "delivery overrides"),
    ("digest", "SHA-256 does not match"),
    # The shared S3 gate rejects this URI before image-local admission.
    ("nonlocal", "S3_INPUT_NOT_READY"),
])
def test_valid_input_does_not_bypass_image_scope(tmp_path, image_order, fault, expected):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        baseline = api.post("/production-orders/validate", json=image_order)
        assert baseline.status_code == 200 and baseline.json()["submission_ready"], baseline.text
        if fault in {"auto", "cuda:9999"}:
            image_order["device"] = fault
        elif fault == "runtime_policy":
            image_order["initialization_policy"] = fault
        elif fault == "simplify":
            image_order["delivery_options"]["onnx_simplify"] = True
        elif fault == "digest":
            image_order["data_bindings"]["image.training_data"]["checksum"] = "sha256:" + "0" * 64
        elif fault == "nonlocal":
            image_order["data_bindings"]["image.training_data"]["uri"] = "s3://synthetic-not-contacted/input.npz"
        preview = api.post("/production-orders/validate", json=image_order)
        assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
        assert expected in preview.text, preview.text
        submitted = api.post("/production-orders", json=image_order)
        assert submitted.status_code == 422 and expected in submitted.text, submitted.text
        assert api.get("/production-orders").json()["orders"] == []
        assert api.get("/jobs").json()["jobs"] == []
