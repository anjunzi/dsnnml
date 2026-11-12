"""The Transformer design HTTP adapter never creates models, jobs or reads data."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_transformer_model_shapes import COMPONENT, parameters


@pytest.mark.parametrize("designed", [False, True])
@pytest.mark.parametrize("symbolic", [False, True])
def test_transformer_http_is_static_and_has_residual_sources(tmp_path, monkeypatch, designed, symbolic):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = {"component": COMPONENT, "parameters": parameters(designed)}
        if symbolic and not designed:
            body["parameters"].pop("seq_len")
        if not symbolic:
            body["parameters"]["seq_len"] = 3
            body["task_dimensions"] = {"batch": 2, "sequence_length": 3}
        response = client.post("/model-architectures/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["parameter_count"] == (770 if designed else None if symbolic else 666)
        assert report["output_shapes"] == {"reconstruction": ["B", "T", 2] if symbolic else [2, 3, 2]}
        assert len([v for v in report["layers"] if v["side_input_sources"]]) == 2
        assert not report["side_effects"] and not report["dispatch_authorized"]
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("extra,code,field", [
    ({"mode": "step"}, "SHAPE_INPUT_INVALID", "mode"),
    ({"task_dimensions": {"sequence_length": 17}}, "SHAPE_INPUT_INVALID", "task_dimensions.sequence_length"),
    ({"parameters": parameters(True, structure={"d_model": 16, "n_heads": 16, "max_len": 4096}),
      "task_dimensions": {"sequence_length": 1025}}, "SHAPE_ATTENTION_BUDGET", "task_dimensions.sequence_length"),
])
def test_transformer_rejections_are_uniform(tmp_path, extra, code, field):
    body = {"component": COMPONENT, "parameters": parameters()}
    body.update(extra)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json=body)
    assert response.status_code == 200 and not response.json()["valid"]
    assert response.json()["error_items"][0]["code"] == code
    assert response.json()["error_items"][0]["location"]["field"] == field
