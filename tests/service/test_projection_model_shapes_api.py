"""Fixed-POD Shape endpoints cannot create/build/evaluate actual numerical models."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("mode", ["project", "encode", "decode", "derivative", "output", "step", "rollout"])
def test_static_projection_http(tmp_path, monkeypatch, mode):
    import torch

    from dsnnml.models.reduction.pod_projection import _ProjectedPODLTI
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape attempted actual model or data access")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        for target, name in ((torch.nn.Module, "__init__"), (_ProjectedPODLTI, "rollout"),
                             (ComputeDeviceRuntime, "catalog"), (ComputeDeviceRuntime, "resolve")):
            monkeypatch.setattr(target, name, forbidden)
        monkeypatch.setattr("dsnnml.models.reduction.pod_projection.project_pod_lti", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        dims = dict(states=3, pod_modes=2, inputs=1, outputs=2)
        if mode == "rollout":
            dims["trajectory_steps"] = 4
        response = client.post("/model-architectures/infer-shapes", json=dict(component="PODProjection", mode=mode,
            parameters=dict(sample_period_seconds=.1), task_dimensions=dims))
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and not result["side_effects"] and not result["dispatch_authorized"]
        assert result["parameter_count"] == 0 and result["shape_status"] == "exact"
        assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == [] and client.get("/production-orders").json()["orders"] == []
