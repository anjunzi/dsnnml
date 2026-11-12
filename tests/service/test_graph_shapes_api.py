"""Public fixed graph Shape is independent of datasets, devices and Run mutation."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_graph_shapes import graph


@pytest.mark.parametrize("rank,physics,designed", [(2, False, False), (None, True, False), (2, True, True)])
def test_graph_shape_http_no_runtime_side_effects(tmp_path, monkeypatch, rank, physics, designed):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("graph Shape accessed runtime state")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-graphs/infer-shapes", json=dict(graph=graph(rank=rank, physics=physics, designed=designed),
            input_shapes={"pod.snapshots": [20, 6]}, task_dimensions={"batch": 2}))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["output_shapes"] == {"reconstructed_field": [2, 6]}
        assert not result["side_effects"] and not result["dispatch_authorized"]
        assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == [] and client.get("/production-orders").json()["orders"] == []
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        for name, definition in schema.items():
            if name.startswith("GraphShape") or name in {"GraphPortShape", "GraphBasisLink"}:
                assert all(p.get("description") for p in definition["properties"].values()), name


def test_graph_shape_error_locations_and_strict_shell(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = dict(graph=graph(), input_shapes={"pod.snapshots": [20, 7]})
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200
        error = response.json()["error_items"][0]
        assert error["code"] == "SHAPE_PORT_MISMATCH" and error["location"]["field"] == "input_shapes.pod.snapshots[1]"
        body["task_dimensions"] = {"batch": True}
        assert client.post("/model-graphs/infer-shapes", json=body).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_shape_matches_real_cpu_job_and_native_snapshot(tmp_path, aggregator):
    from pathlib import Path

    import torch

    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducer, PODReducerConfig
    from tests.service.test_gnn_snapshot_api import request
    from tests.service.test_service_e2e import _wait_terminal

    body = request(tmp_path, aggregator=aggregator, pinn=aggregator == "gat", device="cpu")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-graphs/infer-shapes", json=dict(graph=body["recipe_snapshot"],
            task_dimensions={"batch": 2}, input_shapes={"pod.snapshots": [12, 12], "network.conditions": [12, 2]}))
        assert response.status_code == 200, response.text
        shape = response.json()
        assert shape["valid"] and shape["split_sizes"] == dict(train=6, validation=3, holdout=3)
        assert client.get("/jobs").json()["jobs"] == []
        submitted = client.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        terminal = _wait_terminal(client, job)
        assert terminal["status"] == "succeeded", terminal
        stages = client.get(f"/jobs/{job}/stages").json()
        stage = next(s for s in stages if s["component"] == "GNNTopologyModel")
        payload = torch.load(Path(stage["artifacts"]["native_snapshot"]), map_location="cpu", weights_only=True)
        pod = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
        pod.load_state_dict(payload["pod"]["state_dict"])
        model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).attach_pod(pod).eval()
        model.load_state_dict(payload["state_dict"])
        with torch.no_grad():
            output = model.reconstruct(torch.zeros(2, 2))
        assert shape["output_shapes"] == {"reconstructed_field": list(output.shape)}
        assert shape["parameter_count"] == sum(p.numel() for p in model.parameters())
        assert all(link["basis_shape"] == list(pod.basis.shape) for link in shape["basis_links"])
        assert bool(shape["constraints"]) == payload["physics"]["enabled"]
        assert all(s["status"] == "succeeded" for s in stages)
