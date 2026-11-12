"""Explicit minimal CPU acceptance for newly shipped/updated sample orders."""

import json
import time
import zipfile
from io import BytesIO

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.prepare_cnn_temporal_requests import build_requests
from scripts.prepare_sample_data import prepare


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
        job = _submit_and_check_delivery(client, body)
        assert client.post("/production-orders", json=body).json()["job_id"] == job


def _submit_and_check_delivery(client, body):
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
            pytest.fail("sample CPU timeout")
        time.sleep(.1)
    assert info["status"] == "succeeded", info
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
    return job


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_prepared_cnn_workflow_uses_real_source_and_delivers(sample_pack, tmp_path, dimension):
    def read(path):
        return json.loads((sample_pack / path).read_text(encoding="utf-8"))

    workflow = next(row for row in read("sample_catalog.json")["source_dependent_workflows"]
                    if row["spatial_dimension"] == dimension)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        parent = _submit_and_check_delivery(client, read(workflow["parent_order"]))
        temporal = read(workflow["source_validation_request"])
        preview = client.post(f"/jobs/{parent}/cnn-temporal-source/validate", json=temporal)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        definition = client.post("/component-definitions/validate",
                                 json=read(workflow["definition_validation_request"]))
        assert definition.status_code == 200 and definition.json()["valid"], definition.text
        order = build_requests(temporal, preview.json(), definition.json()["definition"])["production-order.json"]
        preflight = client.post("/production-orders/validate", json=order)
        assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
        _submit_and_check_delivery(client, order)
