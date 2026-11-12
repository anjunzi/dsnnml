"""Shape design stays read-only and does not perform identification or rollout."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_identification_model_shapes import request


@pytest.mark.parametrize("mode", ["identify", "rollout"])
def test_static_identification_http(tmp_path, monkeypatch, mode):
    import torch

    from dsnnml.models.reduction.pod_identification import _IdentifiedPOD
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape must not execute numerical/data/device paths")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        for target, name in ((torch.nn.Module, "__init__"), (_IdentifiedPOD, "rollout"),
                             (ComputeDeviceRuntime, "catalog"), (ComputeDeviceRuntime, "resolve")):
            monkeypatch.setattr(target, name, forbidden)
        monkeypatch.setattr("dsnnml.models.reduction.pod_identification.identify_pod_dynamics", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = request(mode, **({"training_trajectory_steps": [6, 7]} if mode == "identify" else {"trajectory_steps": 4}))
        response = client.post("/model-architectures/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["shape_status"] == "exact" and result["parameter_count"] == 0
        assert result["execution_scope"] == "algorithm_stages" and not result["dispatch_authorized"]
        body["task_dimensions"]["batch"] = "B"
        rejected = client.post("/model-architectures/infer-shapes", json=body).json()
        assert not rejected["valid"] and rejected["error_items"][0]["location"]["field"] == "task_dimensions"
        assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == [] and client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("steps", [[True], ["3"], []])
def test_http_strict_trajectory_list(tmp_path, steps):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json=request(training_trajectory_steps=steps))
        assert response.status_code == 422
