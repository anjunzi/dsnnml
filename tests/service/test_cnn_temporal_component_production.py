"""Saved LSTM definition through real frozen-source production and download."""

import copy

import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def test_custom_lstm_real_production_keeps_definition_in_public_card(trained_source, request_body):
    before = files(trained_source)
    parameters = request_body["recipe_snapshot"]["nodes"][1]["parameters"]
    parameters.pop("hidden_dims")
    parameters.pop("dropout")
    definition = custom_request()["graph"]["nodes"][1]["parameters"]["component_definition"]
    parameters.update(component_definition=definition, epochs=1)
    original = copy.deepcopy(request_body)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post("/model-graphs/validate", json={"graph": request_body["recipe_snapshot"]})
        assert preview.status_code == 200 and preview.json()["production_ready"], preview.text
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = _wait(client, job)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + job + "/card")
        assert card.status_code == 200, card.text
        saved = card.json()["extra"]["training_parameters"]
        assert saved["component_definition"] == definition
        assert not {"hidden_dims", "dropout"} & set(saved)
        model = client.get("/jobs/" + job + "/model")
        assert model.status_code == 200, model.text
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(model.content, sess_options=options, providers=["CPUExecutionProvider"])
        shape = session.get_inputs()[0].shape
        predicted = session.run(None, {"grid_history": np.zeros((2, shape[1]), dtype=np.float32)})[0]
        assert predicted.shape == (2, len(request_body["recipe_snapshot"]["metadata"]["cnn_temporal_data"]["target_variables"]))
        assert np.isfinite(predicted).all()
        inspected = client.post("/jobs/" + job + "/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
        assert request_body == original and files(trained_source) == before
