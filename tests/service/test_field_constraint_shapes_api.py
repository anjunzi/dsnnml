"""Field loss Shape is not inference, operator construction or admission."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_field_constraint_shapes import request


def test_constraint_calculation_http_is_readonly(tmp_path, monkeypatch):
    import pytest
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape attempted runtime physics")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr("dsnnml.training.fixed_field_physics.FixedFieldPhysics.__init__", forbidden)
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr("dsnnml.models.gnn_topology.build_annulus_graph", forbidden)
        monkeypatch.setattr("dsnnml.training.distortion_data.area_weights", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-graphs/infer-shapes", json=request())
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["dispatch_authorized"] is False
        calculation = result["constraints"][0]["calculation"]
        assert calculation["mode"] == "training_loss" and calculation["output_shapes"]["weighted"] == []
        assert not calculation["operators_verified"]
        # Compare the Shape call before independent list queries open SQLite WAL readers.
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == client.get("/production-orders").json()["orders"] == []
