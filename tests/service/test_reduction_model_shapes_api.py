"""Typed non-neural reports require no model, fitting, device or runtime state."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_reduction_model_shapes import parameters


@pytest.mark.parametrize("component,mode,dims", [
    ("DMDReducer", "predict", dict(features=2, prediction_steps=5)),
    ("DMDReducer", "reconstruct", dict(features=2)),
    ("DMDReducer", "frequencies", dict(features=2)),
    ("DMDReducer", "growth_rates", dict(features=2)),
    ("RBFLifter", "forward", dict(source_points=3, target_points=5, coordinate_dim=1)),
    ("RBFLifter", "lift_channels", dict(source_points=3, target_points=5, coordinate_dim=2, channels=3))])
@pytest.mark.parametrize("designed", [False, True])
def test_static_http_no_runtime_side_effects(tmp_path, monkeypatch, component, mode, dims, designed):
    import torch

    from dsnnml.models.reduction.dmd import DMDReducer
    from dsnnml.models.reduction.rbf import RBFLifter
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(DMDReducer, "fit", forbidden)
        monkeypatch.setattr(RBFLifter, "fit", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json=dict(component=component, mode=mode,
            parameters=parameters(component, designed, automatic=True), task_dimensions=dims))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and not result["side_effects"] and not result["dispatch_authorized"]
        assert result["parameter_count"] == 0 and all(v == "float32" for v in result["output_dtypes"].values())
        assert bool(result["data_dependencies"]) == (component == "DMDReducer")
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
