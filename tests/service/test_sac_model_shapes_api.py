"""SAC Shape is read-only and distinguishes network inventory from policy calls."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_sac_model_shapes import COMPONENT, parameters


@pytest.mark.parametrize("mode", ["policy", "networks"])
@pytest.mark.parametrize("designed", [False, True])
def test_sac_http_does_not_touch_training_or_environment(tmp_path, monkeypatch, mode, designed):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("SAC Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        monkeypatch.setattr("dsnnml.training.sac_offline.load_control_environment", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json=dict(component=COMPONENT, mode=mode,
            parameters=parameters(designed), task_dimensions=dict(state_dim=2, action_dim=1)))
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and not report["side_effects"] and not report["dispatch_authorized"]
        assert report["execution_scope"] == ("single_call" if mode == "policy" else "network_inventory")
        assert report["output_shapes"].get("action" if mode == "policy" else "actor_mean") == ["B", 1]
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
        schema = client.get("/openapi.json").json()["components"]["schemas"]["ShapeParameterSummary"]
        assert all(field.get("description") for field in schema["properties"].values())


@pytest.mark.parametrize("dimensions,status,field", [
    ({}, 200, "task_dimensions.state_dim"), ({"state_dim": 2}, 200, "task_dimensions.action_dim"),
    ({"state_dim": True, "action_dim": 1}, 422, None), ({"state_dim": "2", "action_dim": 1}, 422, None),
    ({"state_dim": 2, "action_dim": 17}, 200, "task_dimensions.action_dim")])
def test_sac_http_explicit_dimensions(tmp_path, dimensions, status, field):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json=dict(component=COMPONENT,
            mode="policy", parameters={}, task_dimensions=dimensions))
    assert response.status_code == status
    if field:
        assert not response.json()["valid"] and response.json()["error_items"][0]["location"]["field"] == field
