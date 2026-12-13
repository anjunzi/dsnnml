import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.service.app import create_app

CONTRACT = "cifar100-train-subset-v1"


@pytest.mark.parametrize("fault", [None, "digest", "unversioned", "duplicate", "split", "object", "extra", "shape", "parameters"])
def test_image_subset_http_checks_fixed_identity_and_partition(tmp_path, fault):
    path = tmp_path / "images.npz"
    arrays = dict(images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
                  labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                  source_indices=np.arange(1000, dtype=np.int32),
                  split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100))
    if fault == "duplicate":
        arrays["source_indices"][-1] = 0
    elif fault == "split":
        arrays["split"][9] = 0
    elif fault == "object":
        arrays["labels"] = arrays["labels"].astype(object)
    elif fault == "extra":
        arrays["extra"] = np.zeros(1)
    elif fault == "shape":
        arrays["images"] = arrays["images"].transpose(0, 2, 3, 1)
    np.savez_compressed(path, **arrays)
    before = path.read_bytes()
    artifact = dict(artifact_id="image-subset", version="v1", kind="dataset", format="npz", uri=path.as_uri(),
                    checksum="sha256:" + ("0" * 64 if fault == "digest" else hashlib.sha256(before).hexdigest()),
                    metadata=dict(contract_id=CONTRACT))
    if fault == "unversioned":
        artifact.pop("version")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        request = dict(contract_id=CONTRACT, artifact=artifact)
        if fault == "parameters":
            request["parameters"] = {"epochs": 1}
        response = api.post("/datasets/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] is (fault is None), report
        schema = Path(__file__).resolve().parents[2] / "contracts/dataset-validation-report.schema.json"
        jsonschema.Draft202012Validator(json.loads(schema.read_text(encoding="utf-8"))).validate(report)
        if fault is None:
            assert report["observed"]["partition_counts"] == {"train": 800, "validation": 100, "smoke_holdout": 100}
            assert report["observed"]["source_provenance_verified"] is False
            assert report["observed"]["production_training_supported"] is False
            catalog = api.get("/capabilities/dataset-contracts")
            assert catalog.status_code == 200
            contract = next(item for item in catalog.json()["contracts"] if item["contract_id"] == CONTRACT)
            assert contract["consumers"] == ["ResNet18ImageClassifier"]
            assert contract["bindings"] == ["<image-node-id>.training_data"]
            components = api.get("/capabilities/components")
            assert components.status_code == 200
            classifier = next(item for item in components.json()["components"] if item["component"] == "ResNet18ImageClassifier")
            assert classifier["node_contracts"][0]["execution_shapes"] == ["image_classification_v1"]
            order = dict(name="Unqualified image production", device="cpu", initialization_policy="fresh",
                         requested_delivery_format="onnx", recipe_snapshot=dict(
                             graph_id="unqualified-image", name="Image classification", training_mode="staged",
                             nodes=[dict(node_id="image", component="ResNet18ImageClassifier", kind="neural_network",
                                         input_ports=["training_data"], output_ports=["logits"], parameters={})],
                             edges=[], output_node="image"), data_bindings={"image.training_data": artifact})
            preflight = api.post("/production-orders/validate", json=order)
            assert preflight.status_code == 200, preflight.text
            assert preflight.json()["submission_ready"] is False
            submission = api.post("/production-orders", json=order)
            assert submission.status_code == 422, submission.text
        assert api.get("/jobs").json()["jobs"] == []
    assert path.read_bytes() == before


def test_image_preflight_rejects_oversize_without_reading_past_budget(tmp_path, monkeypatch):
    """The HTTP size limit bounds actual filesystem I/O, including hashing."""
    from dsnnml.service import image_job
    from scripts.verify_cifar100_production import order_for

    path = tmp_path / "oversize.npz"
    payload = b"x" * (4 * 1024 * 1024 + 512)
    path.write_bytes(payload)
    artifact = dict(artifact_id="oversize-image", version="v1", kind="dataset", format="npz",
                    uri=path.as_uri(), checksum="sha256:" + hashlib.sha256(payload).hexdigest(),
                    metadata=dict(contract_id=CONTRACT))
    original_open = Path.open
    read_sizes = []

    class MeteredFile:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size=-1):
            assert size >= 0, "image input must not use an unbounded read"
            chunk = self.stream.read(size)
            read_sizes.append(len(chunk))
            assert sum(read_sizes) <= 4 * 1024 * 1024 + 1, "HTTP preflight exceeded its read budget"
            return chunk

    def metered_open(candidate, mode="r", *args, **kwargs):
        stream = original_open(candidate, mode, *args, **kwargs)
        return MeteredFile(stream) if plain_path(candidate) == path and mode == "rb" else stream

    # Observe the filesystem boundary, not the reader's private implementation.
    monkeypatch.setattr(image_job, "sys", SimpleNamespace(platform="linux"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", metered_open)
            response = api.post("/datasets/validate", json=dict(contract_id=CONTRACT, artifact=artifact))
            assert response.status_code == 200, response.text
            assert response.json()["valid"] is False
            assert "4 MiB" in str(response.json()["findings"])
            assert read_sizes and sum(read_sizes) <= 4 * 1024 * 1024 + 1
            body = order_for(path, artifact["checksum"])
            for endpoint in ("/production-orders/validate", "/production-orders"):
                read_sizes.clear()
                production = api.post(endpoint, json=body)
                if endpoint.endswith("/validate"):
                    assert production.status_code == 200 and not production.json()["submission_ready"]
                else:
                    assert production.status_code == 422
                assert "4 MiB" in production.text
                assert read_sizes and sum(read_sizes) <= 4 * 1024 * 1024 + 1
        assert api.get("/jobs").json()["jobs"] == []
    assert read_sizes and sum(read_sizes) <= 4 * 1024 * 1024 + 1
    assert path.read_bytes() == payload


@pytest.mark.parametrize("fault", ["gpu", "auto", "resume", "options", "bad_digest", "platform", "runner"])
def test_image_order_rejects_unsupported_requests_before_reservation(tmp_path, monkeypatch, fault):
    from scripts.verify_cifar100_production import order_for

    path = tmp_path / "images.npz"
    np.savez_compressed(path, images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
                        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                        source_indices=np.arange(1000, dtype=np.int32),
                        split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100))
    original = path.read_bytes()
    digest = "sha256:" + ("0" * 64 if fault == "bad_digest" else hashlib.sha256(original).hexdigest())
    body = order_for(path, digest)
    if fault in {"gpu", "auto"}:
        body["device"] = "cuda:9999" if fault == "gpu" else "auto"
    elif fault == "resume":
        body["initialization_policy"] = "runtime_policy"
    elif fault == "options":
        body["delivery_options"]["onnx_simplify"] = True

    def unexpected(*args, **kwargs):
        pytest.fail("invalid classification order must not execute")

    # Patch only the platform used by image admission; no native imports or dispatch.
    from dsnnml.service import image_job
    from dsnnml.service.job_manager import JobManager

    monkeypatch.setattr(JobManager, "_enqueue_run", unexpected)
    monkeypatch.setattr(image_job, "sys", SimpleNamespace(platform="win32" if fault == "platform" else "linux"))
    expected = {"gpu": "COMPUTE_DEVICE_UNAVAILABLE", "auto": "INVALID_COMPUTE_DEVICE",
                "resume": "initialization_policy", "options": "without delivery overrides",
                "bad_digest": "SHA-256 does not match", "platform": "requires Linux and a resolved CPU or CUDA device",
                "runner": "requires the default manager with isolated node processes"}[fault]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=unexpected if fault == "runner" else None)) as api:
        preflight = api.post("/production-orders/validate", json=body)
        assert preflight.status_code == 200, preflight.text
        assert not preflight.json()["submission_ready"], preflight.text
        assert expected in preflight.text, preflight.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert expected in response.text, response.text
        assert api.get("/jobs").json()["jobs"] == []
        assert api.get("/production-orders").json()["orders"] == []
    assert path.read_bytes() == original


def test_image_shape_explains_fixed_model_and_residual_edges():
    from dsnnml.domain.model_shapes import infer_model_shapes

    report = infer_model_shapes("ResNet18ImageClassifier", {}, {"batch": 2})
    assert report["valid"]
    assert report["input_shapes"] == {"images": [2, 3, 32, 32]}
    assert report["output_shapes"] == {"logits": [2, 100]}
    adds = [layer for layer in report["layers"] if layer["operation"] == "Add"]
    assert len(adds) == 8
    assert all(layer["side_input_shapes"]["residual"] == layer["output_shape"] for layer in adds)
    assert report["parameter_count"] == 11220132
    assert not infer_model_shapes("ResNet18ImageClassifier", {"epochs": 1})["valid"]


def test_failed_image_run_is_not_retried(tmp_path, monkeypatch):
    from dsnnml.service import image_job
    from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
    from scripts.verify_cifar100_production import order_for

    path = tmp_path / "synthetic.npz"
    np.savez_compressed(path, images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
                        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                        source_indices=np.arange(1000, dtype=np.int32),
                        split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100))
    order = order_for(path, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    attempts = []

    def fail(self, request, **kwargs):
        attempts.append(request.request_id)
        raise RuntimeError("injected failure before classification worker start")

    monkeypatch.setattr(image_job, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(NodeProcessExecutionBackend, "execute", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        started = api.post("/production-orders", json=order)
        assert started.status_code == 202, started.text
        endpoint = "/jobs/" + started.json()["job_id"]
        deadline = time.monotonic() + 10
        while api.get(endpoint).json()["status"] != "failed":
            assert time.monotonic() < deadline
            time.sleep(.05)
        preview = api.post(endpoint + "/retry/validate", json={})
        assert preview.status_code == 200 and "图像分类未开放失败重试" in preview.text
        retry = api.post(endpoint + "/retry", json={})
        assert retry.status_code == 409 and "图像分类未开放失败重试" in retry.text
        assert "/retrain" in retry.json()["error"]["suggestion"]
        assert "/retrain" in preview.text
        assert api.get(endpoint + "/model").status_code == 409
        for nodes in ([None], [{"component": "LSTMBlackbox"}]):
            invalid = api.post(endpoint + "/retrain", json={"recipe_snapshot": {"nodes": nodes}})
            assert invalid.status_code == 422, invalid.text
        assert len(api.get("/jobs").json()["jobs"]) == len(attempts) == 1
