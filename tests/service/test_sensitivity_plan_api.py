import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def body():
    return {"method": "morris", "bounds": [[0, 1], [0, 2]], "input_names": ["转速", "流量"], "sample_count": 4}


def test_plan_is_readonly_and_does_not_claim_model_readiness(tmp_path, monkeypatch):
    from dsnnml.inference import InferenceEngine

    monkeypatch.setattr(InferenceEngine, "__init__", lambda *a, **k: pytest.fail("planner loaded inference engine"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/sensitivity/plan", json=body())
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and not result["persisted"]
        assert not result["model_checked"] and not result["execution_supported"]
        assert result["plan"]["evaluation_rows"] == 12
        assert result["plan"]["delta_frac"] == .1
        assert "immutable_model_identity" in result["pending_checks"]
        assert client.get("/jobs").json()["jobs"] == []
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        assert all(field.get("description") for field in schemas["SensitivityPlanRequest"]["properties"].values())


@pytest.mark.parametrize("patch", [
    {"sample_count": True}, {"sample_count": "4"}, {"bounds": [[True, 1]]},
    {"bounds": [[0, 0], [0, 1]]}, {"input_names": ["重复", "重复"]},
    {"method": "sobol", "delta_frac": .1}, {"delta_frac": None},
    {"model_path": "C:/private/model.onnx"}, {"seed": -1},
])
def test_reject_without_jobs(tmp_path, patch):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/sensitivity/plan", json=dict(body(), **patch))
        assert response.status_code == 422, response.text
        assert "error" in response.json()
        assert client.get("/jobs").json()["jobs"] == []


def test_sobol_default_and_cumulative_budget(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/sensitivity/plan", json=dict(body(), method="sobol"))
        assert response.status_code == 200, response.text
        assert response.json()["plan"]["evaluation_rows"] == 16
        assert "delta_frac" not in response.json()["plan"]
        value = dict(body(), sample_count=4096, bounds=[[0, 1]] * 32, input_names=[str(i) for i in range(32)])
        response = client.post("/sensitivity/plan", json=value)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "SENSITIVITY_PLAN_INVALID"
