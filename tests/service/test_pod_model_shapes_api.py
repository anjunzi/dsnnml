"""POD dimensions never trigger fitting, data access or job admission."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_pod_model_shapes import parameters


@pytest.mark.parametrize("component,mode,params", [
    ("PODReducer", "forward", {}), ("PODReducer", "encode", parameters(True)),
    ("PODReducer", "decode", parameters()), ("PODDecoder", "decode", {})])
def test_pod_http_is_static(tmp_path, monkeypatch, component, mode, params):
    import torch

    from dsnnml.models.reduction.pod import PODReducer
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("POD Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(PODReducer, "fit", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json=dict(component=component, mode=mode,
            parameters=params, task_dimensions=dict(features=5, fit_samples=3)))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["parameter_count"] == 0
        assert not result["side_effects"] and not result["dispatch_authorized"]
        assert result["shape_status"] == ("symbolic" if params else "data_dependent")
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("dims,status", [({"features": True}, 422), ({"features": "5"}, 422),
    ({}, 200), ({"features": 0}, 200), ({"features": 5, "fit_samples": 1}, 200)])
def test_pod_http_strict_dimensions(tmp_path, dims, status):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json=dict(component="PODReducer", parameters={}, task_dimensions=dims))
    assert response.status_code == status
    if status == 200:
        assert not response.json()["valid"] and response.json()["error_items"][0]["location"]["field"].startswith("task_dimensions.")
