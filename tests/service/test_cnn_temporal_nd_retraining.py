"""Run the same bounded fresh/retrain contract against actual 1D/3D sources."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_nd_api import request_body as request_body
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_retraining import (  # noqa: F401
    test_default_and_fresh_retraining_use_spawned_nodes,
    test_public_fresh_retrain_and_interrupted_owned_retry,
)


@pytest.mark.parametrize("fault", ["gpu", "fmu", "options", "dimension"])
def test_invalid_fresh_request_does_not_create_order(trained_source, request_body, fault):
    body = copy.deepcopy(request_body)
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    if fault == "gpu":
        body["device"] = "cuda:9999"
    elif fault == "fmu":
        body["requested_delivery_format"] = "fmu"
    elif fault == "options":
        body["delivery_options"]["onnx_simplify"] = True
    else:
        parameters = body["recipe_snapshot"]["metadata"]["cnn_temporal_data"]
        parameters["spatial_dimension"] = 3 if parameters["spatial_dimension"] == 1 else 1
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        before = client.get("/jobs").json()
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json() == before
