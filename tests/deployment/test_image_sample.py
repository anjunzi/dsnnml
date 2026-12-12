"""The portable sample command includes synthetic images, never CIFAR originals."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.prepare_sample_data import prepare


def test_prepared_image_sample_is_synthetic_and_relocatable(tmp_path):
    root = tmp_path / "prepared"
    report = prepare(root)
    samples = [item for item in report["samples"] if item["components"] == ["ResNet18ImageClassifier"]]
    assert len(samples) == 1
    entry = samples[0]
    order = json.loads((root / entry["file"]).read_text(encoding="utf-8"))
    artifact = order["data_bindings"]["image.training_data"]
    assert artifact["metadata"]["synthetic"] is True
    assert artifact["metadata"]["source_provenance_verified"] is False
    assert artifact["artifact_id"] == "synthetic-image-classifier-v1"
    assert order["device"] == "cpu" and order["initialization_policy"] == "fresh"
    assert order["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] == 1
    data = root / Path(entry["file"]).parent / "images.npz"
    original = data.read_bytes()
    assert artifact["checksum"] == "sha256:" + hashlib.sha256(original).hexdigest()
    with np.load(data, allow_pickle=False) as archive:
        assert set(archive.files) == {"images", "labels", "source_indices", "split"}
        assert archive["images"].shape == (1000, 3, 32, 32)
        assert archive["images"].dtype == np.uint8
        assert np.unique(archive["images"]).size > 1
        assert np.bincount(archive["split"]).tolist() == [800, 100, 100]
    request = json.loads((root / Path(entry["file"]).parent / entry["validation"][0]["request_file"]).read_bytes())
    assert request["parameters"] == {}
    assert entry["validation"][0]["report"]["valid"]
    relocated = tmp_path / "relocated"
    copied = prepare(relocated, source=root)
    new = next(item for item in copied["samples"] if item["file"] == entry["file"])
    relocated_order = json.loads((relocated / new["file"]).read_bytes())
    ref = relocated_order["data_bindings"]["image.training_data"]
    assert ref["uri"].startswith(relocated.as_uri()) and ref["checksum"] == artifact["checksum"]
    assert (relocated / data.relative_to(root)).read_bytes() == data.read_bytes() == original
    assert report["training_executed"] is copied["training_executed"] is False


def test_image_generator_is_repeatable_and_refuses_overwrite(tmp_path):
    from scripts.generate_image_sample import generate

    first, second = generate(tmp_path / "first"), generate(tmp_path / "second")
    assert (first / "images.npz").read_bytes() == (second / "images.npz").read_bytes()
    original = {path.name: path.read_bytes() for path in first.iterdir()}
    with pytest.raises(FileExistsError):
        generate(first)
    assert {path.name: path.read_bytes() for path in first.iterdir()} == original


@pytest.mark.skipif(sys.platform != "linux", reason="classification HTTP only qualified on Linux")
def test_prepared_image_order_passes_linux_readonly_preflight(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    root = tmp_path / "prepared"
    prepare(root)
    order = json.loads((root / "minimal_image_classifier/production_order.json").read_bytes())
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        response = api.post("/production-orders/validate", json=order)
        assert response.status_code == 200 and response.json()["submission_ready"], response.text
        assert api.get("/jobs").json()["jobs"] == []
        assert api.get("/production-orders").json()["orders"] == []
