"""Design explanation cannot load or authorize a pinned CNN source."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_cnn_temporal_shapes import request


@pytest.mark.parametrize("dim", [None, 1, 2, 3])
def test_shape_http_never_reads_source_or_creates_run(tmp_path, monkeypatch, dim):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("static Shape attempted runtime operation")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr("dsnnml.service.cnn_temporal_source.load_cnn_temporal_source", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = request(dim)
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["execution_shape"] == "cnn_temporal_v1", result
        assert result["output_shapes"] == {"next_targets": [3, 2]}
        assert result["parameter_count"] == result["parameter_counts"]["trainable"]
        assert not result["source_bindings"]["cnn"]["weights_verified"] and not result["dispatch_authorized"]
        body.pop("source_models")
        missing = client.post("/model-graphs/infer-shapes", json=body).json()
        assert not missing["valid"] and missing["error_items"][0]["location"]["field"] == "source_models"
        # Compare the Shape call before independent list queries open SQLite WAL readers.
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == client.get("/production-orders").json()["orders"] == []
