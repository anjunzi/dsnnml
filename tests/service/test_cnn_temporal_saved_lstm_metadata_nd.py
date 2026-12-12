"""Saved LSTM original identity and numeric checks with Conv1d/Conv3d sources."""

import json

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_saved_lstm_metadata import (  # noqa: F401
    test_original_saved_lstm_definition_is_not_flattened_away,
    test_rehashed_saved_lstm_model_and_metadata_cannot_replace_original_definition,
    test_saved_lstm_batch1_2_4_native_and_onnx_match,
    test_saved_lstm_metadata_schema_matches_original,
    test_saved_lstm_source_free_reader_preserves_original_files,
    test_saved_lstm_unstamped_old_export_is_not_backfilled,
)
from tests.service.test_s3_cnn_temporal_output_http import cnn_outputs
from tests.service.test_s3_production_inputs import terminal


@pytest.fixture(scope="module")
def original_lstm(sample, trained_source):
    outputs, sdk = cnn_outputs(sample)
    with outputs.store, TestClient(create_app(jobs_dir=trained_source.parent, s3_outputs=outputs)) as api:
        request = json.loads((sample / "temporal_validation.json").read_text("utf-8"))
        response = api.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=request)
        assert response.status_code == 200 and response.json()["valid"], response.text
        graph = recipe(trained_source.name, response.json()["report"]["source"]["source_identity"], request["parameters"])
        graph["nodes"][1]["parameters"] = dict(custom_request()["graph"]["nodes"][1]["parameters"], epochs=1)
        body = dict(name="ND saved LSTM original metadata", initialization_policy="fresh", recipe_snapshot=graph,
                    data_bindings={"cnn.training_data": request["artifact"]}, device="cpu",
                    requested_delivery_format="onnx",
                    delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
        preflight = api.post("/production-orders/validate", json=body)
        assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
        submitted = api.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        run = submitted.json()["job_id"]
        done = terminal(api, run)
        assert done["status"] == "succeeded" and done.get("publication") is None, done
        assert not sdk.puts and not sdk.objects
        order = api.get(f"/production-orders/{done['order_id']}").json()["order"]
    return trained_source.parent / run, order, trained_source
