"""Saved LSTM definitions and completed batch checkpoints use the same readonly seam."""

import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


@pytest.mark.parametrize("interval", [0, 1])
def test_saved_lstm_fresh_order_epoch_and_batch_payloads_are_readonly(trained_source, request_body, interval):
    request_body["initialization_policy"] = "fresh"
    parameters = request_body["recipe_snapshot"]["nodes"][1]["parameters"]
    parameters.pop("hidden_dims")
    parameters.pop("dropout")
    parameters.update(epochs=1, checkpoint_interval_batches=interval,
                      component_definition=custom_request()["graph"]["nodes"][1]["parameters"]["component_definition"])
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        root = trained_source.parent / job
        before = files(root), files(trained_source)
        response = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["status"] == "semantics_verified", result
        assert {"model_and_optimizer_payload", "selected_model_binding"} <= set(result["checks"])
        assert result["model_identity"] == json.loads((root / "cnn_temporal_delivery.json").read_bytes())["model_identity"]
        assert not result["training_performed"] and not result["cleanup_allowed"]
        assert (files(root), files(trained_source)) == before
