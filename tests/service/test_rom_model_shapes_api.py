"""ROM Shape HTTP must remain a pure design call, including compound stages."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_rom_model_shapes import parameters


@pytest.mark.parametrize("component", ["KrylovReducer", "BalancedTruncationReducer"])
@pytest.mark.parametrize("mode", ["reduce", "transfer_function"])
@pytest.mark.parametrize("designed", [False, True])
def test_rom_http_no_runtime_work(tmp_path, monkeypatch, component, mode, designed):
    import torch

    from dsnnml.models.reduction import BalancedTruncationReducer, KrylovReducer, StateSpaceModel
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("ROM Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        for target, name in ((torch.nn.Module, "__init__"), (KrylovReducer, "reduce"),
                             (KrylovReducer, "reduce_with_projection"),
                             (BalancedTruncationReducer, "reduce_with_projection"),
                             (BalancedTruncationReducer, "reduce"), (StateSpaceModel, "transfer_function"),
                             (ComputeDeviceRuntime, "catalog"), (ComputeDeviceRuntime, "resolve")):
            monkeypatch.setattr(target, name, forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json=dict(component=component, mode=mode,
            parameters=parameters(component, designed), task_dimensions=dict(states=4, inputs=1, outputs=1)))
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and not report["side_effects"] and not report["dispatch_authorized"]
        assert report["parameter_count"] == 0 and report["layers"]
        assert report["execution_scope"] == ("algorithm_stages" if mode == "reduce" else "single_call")
        if mode == "transfer_function":
            assert report["output_dtypes"] == {"response": "complex128"}
            assert len([r for r in report["layers"] if r["repeat_count"] == "F"]) == 6
        assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == [] and client.get("/production-orders").json()["orders"] == []
