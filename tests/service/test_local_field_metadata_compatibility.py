"""Existing local production remains usable without remote delivery identity."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order before app/pandas
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import terminal

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("missing", ["version", "checksum"])
def test_local_graph_without_optional_identity_keeps_local_onnx(tmp_path, missing):
    sample = ROOT / "sample_data/minimal_field_chain"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    data = sample / "field_training_minimal.npz"
    for ref in body["data_bindings"].values():
        ref["uri"] = data.as_uri()
        ref.pop(missing)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        preview = api.post("/production-orders/validate", json=body)
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "succeeded", json.dumps(result, ensure_ascii=False)
        assert result.get("publication") is None
        model = api.get(f"/jobs/{job}/model")
        assert model.status_code == 200, model.text
        onnx.checker.check_model(onnx.load_model_from_string(model.content))
        assert api.get(f"/jobs/{job}/card").status_code == 200
    assert not (jobs / job / "inference_metadata.json").exists()


@pytest.mark.parametrize("kind", ["graph", "fixed"])
@pytest.mark.parametrize("missing", ["version", "checksum"])
def test_remote_field_output_still_requires_original_identity(tmp_path, kind, missing):
    from tests.service.test_s3_fixed_field_output_http import field_outputs, field_request
    from tests.service.test_s3_graph_field_output_http import graph_outputs, graph_request

    outputs, sdk = graph_outputs(tmp_path) if kind == "graph" else field_outputs()
    body, _ = graph_request(tmp_path) if kind == "graph" else field_request(tmp_path)
    for ref in body["data_bindings"].values():
        ref.pop(missing)
    jobs = tmp_path / "jobs"
    try:
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = terminal(api, job)
            assert result["status"] == "failed", json.dumps(result, ensure_ascii=False)
            expected = ("graph field metadata requires the original owner receipt" if kind == "graph"
                        else "field inference metadata requires its original role receipt")
            assert expected in result["error"], result
            assert sdk.puts == [] and sdk.objects == {}
        assert not (jobs / job / "inference_metadata.json").exists()
    finally:
        outputs.store.close()


@pytest.mark.parametrize("missing", ["version", "checksum"])
def test_local_fixed_field_without_optional_identity_keeps_local_onnx(tmp_path, missing):
    sample = ROOT / "sample_data/minimal_field_surrogate"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    ref = body["data_bindings"]["surrogate.training_data"]
    ref["uri"] = (sample / "field_surrogate_training_minimal.npz").as_uri()
    ref.pop(missing)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        preview = api.post("/production-orders/validate", json=body)
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "succeeded", json.dumps(result, ensure_ascii=False)
        assert result.get("publication") is None
        model = api.get(f"/jobs/{job}/model")
        assert model.status_code == 200, model.text
        onnx.checker.check_model(onnx.load_model_from_string(model.content))
        assert api.get(f"/jobs/{job}/card").status_code == 200
    assert not (jobs / job / "inference_metadata.json").exists()
