"""Blackbox Shape HTTP is a pure report, never factory construction or dispatch."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_blackbox_graph_shapes import body


@pytest.mark.parametrize("custom,batch", [(False, 1), (False, "B"), (True, 3)])
def test_blackbox_shape_readonly_http(tmp_path, monkeypatch, custom, batch):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape tried to construct or execute a model/constraint")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr("dsnnml.training.constraint_registry.build_blackbox_constraints", forbidden)
        monkeypatch.setattr("dsnnml.training.constraint_registry.build_candidate_blackbox_constraints", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        request = body(custom)
        request["task_dimensions"]["batch"] = batch
        response = client.post("/model-graphs/infer-shapes", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and not result["side_effects"] and not result["dispatch_authorized"]
        assert result["output_shapes"] == {"predictions": [batch, 2, 3]}
        calc = result["constraints"][0]["calculation"]
        assert calc["contract"] == "blackbox-residual-shapes-v1" and calc["strict_rules"] == custom
        assert calc["penalty_enabled"] and calc["training_output_shapes"]["weighted"] == []
        if batch == "B":
            assert calc["layer_conditions"] and any(layer["output_dtype"] == "int64" for layer in calc["layers"])
        # Compare the Shape call before independent list queries open SQLite WAL readers.
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == client.get("/production-orders").json()["orders"] == []


def test_blackbox_contract_errors_and_complete_example(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        request = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration/blackbox_constraint_shape_request.json").read_text(encoding="utf-8"))
        result = client.post("/model-graphs/infer-shapes", json=request).json()
        assert result["valid"], result
        assert len(result["constraints"][0]["calculation"]["resolved_equations"]) == 5
        request["input_shapes"]["network.training_data.output_variables"] = [21, 3]
        result = client.post("/model-graphs/infer-shapes", json=request).json()
        assert not result["valid"] and result["error_items"][0]["location"]["field"] == "input_shapes"
        request["task_dimensions"]["batch"] = True
        assert client.post("/model-graphs/infer-shapes", json=request).status_code == 422
