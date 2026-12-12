"""Read-only fixed template HTTP, including separate internal reports."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_field_template_shapes import request


@pytest.mark.parametrize("mode", ["inference", "forward", "reconstruct_channels", "step"])
def test_http_without_model_or_device_or_order(tmp_path, monkeypatch, mode):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("static template explanation attempted runtime work")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = request(rank=None)
        body["mode"] = mode
        if mode == "step":
            body["task_dimensions"]["batch"] = 1
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["shape_status"] == "data_dependent"
        assert result["nodes"][0]["call"] is None
        assert result["nodes"][0]["internal_calls"]["lstm"]["parameter_count"] is None
        # Compare the Shape call before independent list queries open SQLite WAL readers.
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


def test_error_location_and_adapter_schema(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = request()
        body["input_shapes"] = {}
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200
        error = response.json()["error_items"][0]
        assert error["location"]["field"] == "input_shapes"
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        assert all(field.get("description") for field in schema["GraphShapeAdapter"]["properties"].values())
        body = request()
        body["mode"] = "arbitrary"
        assert client.post("/model-graphs/infer-shapes", json=body).status_code == 422
