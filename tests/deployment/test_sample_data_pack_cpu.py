"""CPU by default; opt in to one real CUDA device with DSNNML_TEST_CUDA."""

import json
import os
import re
import time
import zipfile
from io import BytesIO

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.prepare_cnn_temporal_requests import build_requests
from scripts.prepare_sample_data import prepare

CUDA_GROUPS = {
    "minimal_lstm_blackbox", "minimal_cnn_field", "minimal_cnn_1d", "minimal_cnn_3d",
    "minimal_transformer_anomaly", "minimal_sac_simulation", "minimal_field_chain",
    "minimal_field_surrogate", "minimal_same_grid_temporal", "minimal_joint_temporal",
}


@pytest.fixture(scope="module")
def sample_pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("sample-cpu") / "pack"
    prepare(root)
    return root


@pytest.mark.parametrize("group,filename", [
    ("minimal_lstm_blackbox", "production_order.local.json"),
    ("minimal_cnn_field", "production_order.local.json"),
    ("minimal_cnn_1d", "production_order.json"),
    ("minimal_cnn_3d", "production_order.json"),
    ("minimal_transformer_anomaly", "production_order.local.json"),
    ("minimal_sac_simulation", "production_order.local.json"),
    ("minimal_modal_compensation", "production_order.local.json"),
    ("minimal_field_chain", "production_order.local.json"),
    ("minimal_field_surrogate", "production_order.local.json"),
    ("minimal_same_grid_temporal", "production_order.local.json"),
    ("minimal_joint_temporal", "production_order.local.json"),
    ("minimal_rbf_reconstruction", "production_order.local.json"),
    ("minimal_pod_projection", "production_order.json"),
    ("minimal_pod_identification", "production_order.json"),
    *[("minimal_reduction_rom", f"production_order.{kind}.local.json")
      for kind in ("pod", "dmd", "krylov", "balanced_truncation")],
])
def test_sample_order_real_cpu_http_delivery(sample_pack, tmp_path, group, filename):
    body = json.loads((sample_pack / group / filename).read_text(encoding="utf-8"))
    assert body["device"] == "cpu"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        if "DSNNML_TEST_CUDA" in os.environ:
            device = os.environ["DSNNML_TEST_CUDA"]
            assert re.fullmatch(r"cuda:[0-9]+", device)
            catalog = client.get("/capabilities/devices").json()
            assert device in {d["id"] for d in catalog["devices"] if d["available"]}, catalog
            body["device"] = device
            if group not in CUDA_GROUPS:
                report = client.post("/production-orders/validate", json=body).json()
                assert not report["valid"] and not report["submission_ready"]
                assert report["error_items"][0]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"
                refused = client.post("/production-orders", json=body)
                assert refused.status_code == 422 and refused.json()["error"]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"
                assert client.get("/jobs").json()["jobs"] == []
                return
        job = _submit_and_check_delivery(client, body)
        assert client.post("/production-orders", json=body).json()["job_id"] == job


def _submit_and_check_delivery(client, body):
    report = client.post("/production-orders/validate", json=body).json()
    assert report["valid"] and report["submission_ready"], report["error_items"]
    assert report["resolved_device"] == body["device"]
    response = client.post("/production-orders", json=body)
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    deadline = time.monotonic() + 180
    while True:
        result = client.get("/jobs/" + job)
        assert result.status_code == 200, result.text
        info = result.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            break
        if time.monotonic() > deadline:
            client.post("/jobs/" + job + "/cancel", json={"reason": "sample acceptance timeout"})
            pytest.fail("sample delivery timeout on " + body["device"])
        time.sleep(.1)
    assert info["status"] == "succeeded", info
    assert info["device"] == body["device"]
    card = client.get("/jobs/" + job + "/card")
    assert card.status_code == 200, card.text
    if body["requested_delivery_format"] == "bundle":
        bundle = client.get("/jobs/" + job + "/bundle")
        assert bundle.status_code == 200, bundle.text
        with zipfile.ZipFile(BytesIO(bundle.content)) as archive:
            assert archive.testzip() is None and "manifest.json" in archive.namelist()
    else:
        model = client.get("/jobs/" + job + "/model")
        assert model.status_code == 200, model.text
        onnx.checker.check_model(onnx.load_from_string(model.content))
        if "DSNNML_TEST_ORT_CUDA" in os.environ:
            _verify_cuda_download(model.content, body["recipe_snapshot"]["nodes"])
    return job


def _verify_cuda_download(raw, nodes):
    """Exercise the exact downloaded bytes, including nonzero state inputs."""
    import onnxruntime as ort

    from dsnnml.inference import CudaOnnxSession

    cpu = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    gpu = CudaOnnxSession(raw, device=os.environ["DSNNML_TEST_ORT_CUDA"])
    feeds = {}
    for value in cpu.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in value.shape]
        assert value.type == "tensor(float)", value
        feeds[value.name] = np.linspace(.1, .5, num=int(np.prod(shape)), dtype=np.float32).reshape(shape)
    expected = cpu.run(None, feeds)
    actual = gpu.run(None, feeds)
    proof = gpu.execution_info()
    print([node["component"] for node in nodes], proof)
    assert proof["cuda_ops"] and len(expected) == len(actual) > 0
    for lhs, rhs in zip(actual, expected):
        assert np.isfinite(lhs).all() and lhs.shape == rhs.shape
        np.testing.assert_allclose(lhs, rhs, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_prepared_cnn_workflow_uses_real_source_and_delivers(sample_pack, tmp_path, dimension):
    def read(path):
        return json.loads((sample_pack / path).read_text(encoding="utf-8"))

    workflow = next(row for row in read("sample_catalog.json")["source_dependent_workflows"]
                    if row["spatial_dimension"] == dimension)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        device = os.environ.get("DSNNML_TEST_CUDA", "cpu")
        parent = _submit_and_check_delivery(client, dict(read(workflow["parent_order"]), device=device))
        temporal = read(workflow["source_validation_request"])
        preview = client.post(f"/jobs/{parent}/cnn-temporal-source/validate", json=temporal)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        definition = client.post("/component-definitions/validate",
                                 json=read(workflow["definition_validation_request"]))
        assert definition.status_code == 200 and definition.json()["valid"], definition.text
        order = build_requests(temporal, preview.json(), definition.json()["definition"])["production-order.json"]
        order["device"] = device
        if device != "cpu":
            # The shipped CPU request uses batch recovery; never strip it automatically.
            refused = client.post("/production-orders/validate", json=order).json()
            assert not refused["submission_ready"] and refused["error_items"][0]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"
            order["recipe_snapshot"]["nodes"][1]["parameters"]["checkpoint_interval_batches"] = 0
        job = _submit_and_check_delivery(client, order)
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["device"] == device
        assert card["evaluation"]["onnx_parity"]["passed"]
        inspection = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate")
        assert inspection.status_code == 200 and inspection.json()["status"] == "semantics_verified", inspection.text
