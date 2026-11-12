"""GNN static reports preserve data dependencies without touching runtime state."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_gnn_model_shapes import COMPONENT, parameters


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("rank", ["R", 2])
def test_gnn_http_is_static_and_does_not_claim_field_reconstruction(tmp_path, monkeypatch, aggregator, designed, rank):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("GNN Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json={"component": COMPONENT,
            "parameters": parameters(aggregator, designed), "task_dimensions": {"pod_modes": rank}})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["output_shapes"] == {"coefficients": ["B", rank]}
        assert report["shape_status"] == ("data_dependent" if rank == "R" else "symbolic")
        assert bool(report["data_dependencies"]) == (rank == "R")
        assert report["topology"]["max_neighbors"] == (4 if aggregator == "gat" else 3)
        assert not report["side_effects"] and not report["dispatch_authorized"]
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
        schema = client.get("/openapi.json").json()["components"]["schemas"]["ShapeTopology"]
        assert all(field.get("description") for field in schema["properties"].values())


@pytest.mark.parametrize("rank,status", [(True, 422), ("2", 422), (0, 200), (7, 200)])
def test_rank_validation_is_strict(tmp_path, rank, status):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json={"component": COMPONENT,
            "parameters": parameters(), "task_dimensions": {"pod_modes": rank}})
    assert response.status_code == status
    if status == 200:
        assert not response.json()["valid"]
        assert response.json()["error_items"][0]["location"]["field"] == "task_dimensions.pod_modes"
