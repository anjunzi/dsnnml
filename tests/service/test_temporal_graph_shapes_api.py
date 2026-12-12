"""Static history/Joint Shape HTTP does not enter the training lifecycle."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_temporal_graph_shapes import request


@pytest.mark.parametrize("joint,designed", [(False, False), (False, True), (True, False)])
def test_readonly_shapes_and_original_job_state(tmp_path, monkeypatch, joint, designed):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("graph Shape attempted runtime work")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = request(joint, designed)
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["output_shapes"] == {"next_field": [2, 6]}
        assert result["input_shapes"] == {"history": [2, 18]}
        assert result["execution_shape"] == ("joint_temporal_v1" if joint else "same_grid_temporal_v1")
        assert not result["dispatch_authorized"]
        # Compare the Shape call before independent list queries open SQLite WAL readers.
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
        body["mode"] = "step"
        result = client.post("/model-graphs/infer-shapes", json=body).json()
        assert not result["valid"] and result["error_items"][0]["location"]["field"] == "mode"
