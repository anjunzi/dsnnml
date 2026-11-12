"""Real default CPU node process for minimal standalone identification."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_execution import sources


def order(tmp_path):
    basis, train, evaluation = sources(tmp_path)
    recipe = json.loads((Path(__file__).resolve().parents[2] / "contracts/examples/pod-identification-recipe.json").read_text(encoding="utf-8"))
    return {"order_id": "identified-order", "name": "identification", "device": "cpu",
            "requested_delivery_format": "bundle", "idempotency_key": "once", "recipe_snapshot": recipe,
            "data_bindings": {"identify.basis": basis, "identify.training_0": train[0], "identify.evaluation_0": evaluation[0]},
            "acceptance_criteria": [{"criterion_id": "outputs", "metric": "max_output_relative_l2", "operator": "lte",
                                      "threshold": 1e-10, "scope": "end_to_end", "unit": "1", "required": True}]}


def test_real_default_order_delivery(tmp_path):
    request = order(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        identifier = response.json()["job_id"]
        result = _wait(client, identifier)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + identifier + "/card").json()
        assert card["training"]["mode"] == "discrete_affine_least_squares"
        assert client.get("/jobs/" + identifier + "/bundle").status_code == 200
        assert "node_process" in client.get("/jobs/" + identifier + "/stages").text
        assert client.post("/production-orders", json=request).json()["job_id"] == identifier


@pytest.mark.parametrize("fault", ["gpu", "fresh", "role", "port", "onnx", "trainable"])
def test_rejected_before_new_job(tmp_path, fault):
    request = order(tmp_path)
    if fault == "gpu":
        request["device"] = "cuda"
    elif fault == "fresh":
        request["initialization_policy"] = "fresh"
    elif fault == "role":
        request["data_bindings"]["identify.training_0"]["metadata"]["role"] = "evaluation"
    elif fault == "port":
        request["recipe_snapshot"]["nodes"][0]["input_ports"][1] = "training_2"
    elif fault == "trainable":
        request["recipe_snapshot"]["nodes"][0]["trainable"] = True
    else:
        request["requested_delivery_format"] = "onnx"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/production-orders", json=request)
        assert result.status_code == 422, result.text
        assert client.get("/jobs").json()["jobs"] == []
