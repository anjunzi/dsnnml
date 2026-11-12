"""Modal architecture HTTP explains coefficients without touching training or data."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("rank", [None, 3])
def test_modal_http_no_runtime_work(tmp_path, monkeypatch, rank):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape attempted numerical work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.training.modal_data.prepare_modal_supervision", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        dims = dict(batch=2, features=3)
        if rank is not None:
            dims["pod_modes"] = rank
        body = dict(component="ModalTruncationCompensator", mode="forward", parameters=dict(n_low=1, hidden=4), task_dimensions=dims)
        response = client.post("/model-architectures/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and not result["dispatch_authorized"] and not result["side_effects"]
        assert result["output_shapes"]["high_coefficients"] == [2, "Q" if rank is None else 2]
        assert result["parameter_count"] == (None if rank is None else 38)
        body["parameters"]["n_high"] = 2
        invalid = client.post("/model-architectures/infer-shapes", json=body).json()
        assert not invalid["valid"] and invalid["error_items"][0]["location"]["field"] == "parameters.n_high"
        assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == [] and client.get("/production-orders").json()["orders"] == []
