"""Generated candidate examples use actual parents and different synthetic data."""

import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.prepare_sample_data import prepare
from tests.service.test_cnn_api import _wait


@pytest.mark.parametrize("stem,group", [("cnn", "minimal_cnn_field"), ("field", "minimal_field_surrogate")])
def test_generated_parent_and_candidate_http_chain(tmp_path, stem, group):
    root = tmp_path / "samples"
    prepare(root)
    body = json.loads((root / group / "production_order.local.json").read_text("utf-8"))
    body["delivery_options"] = {"onnx_simplify": False, "fmu_readiness_check": False}
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    request = json.loads((root / "workflows" / (stem + "-candidate-request.json")).read_text("utf-8"))
    source = next(iter(body["data_bindings"].values()))
    assert source["checksum"] != request["artifact"]["checksum"]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        result = _wait(client, parent)
        assert result["status"] == "succeeded", result
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post(f"/jobs/{parent}/candidates", json=request)
        assert response.status_code == 202, response.text
        candidate = response.json()["job_id"]
        result = _wait(client, candidate)
        assert result["status"] == "succeeded", result
        assert candidate != parent
        assert client.get(f"/jobs/{candidate}/model").status_code == 200
        assert client.get(f"/jobs/{parent}/model").status_code == 200
