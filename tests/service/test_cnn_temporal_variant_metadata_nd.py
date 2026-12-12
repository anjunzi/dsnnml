"""VAR-02 source-free original descriptions for Conv1d and Conv3d."""

import json
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_inference_metadata import reader_args
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS
from tests.service.test_cnn_temporal_variant_metadata import (  # noqa: F401
    test_custom_cnn_annotated_onnx_matches_native_batch1_2_4,
    test_custom_cnn_description_can_be_rechecked_without_source_or_dataset,
    test_rehashed_model_and_description_cannot_forge_source_evidence,
)


@pytest.fixture(scope="module")
def original_cnn(trained_source, sample):
    validation = json.loads((sample / "temporal_validation.json").read_text())
    with TestClient(create_app(jobs_dir=trained_source.parent)) as api:
        preview = api.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        graph = recipe(trained_source.name, preview.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = dict(OPTIONS, epochs=1)
        body = dict(name="VAR02 ND original metadata", initialization_policy="fresh", recipe_snapshot=graph,
            data_bindings={"cnn.training_data": validation["artifact"]}, device="cpu", requested_delivery_format="onnx",
            delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
        checked = api.post("/production-orders/validate", json=body)
        assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run = response.json()["job_id"]
        state = _wait(api, run)
        assert state["status"] == "succeeded", state
        order = api.get(f"/production-orders/{state['order_id']}").json()["order"]
    return trained_source.parent / run, order, trained_source


def test_nd_original_description_tracks_actual_axes_and_definition(original_cnn):
    root, order, source = original_cnn
    value = validate_cnn_temporal_metadata(**reader_args(original_cnn))
    dimension = order["recipe_snapshot"]["metadata"]["cnn_temporal_data"]["spatial_dimension"]
    expected_shape, expected_width, expected_layout = {
        1: ([7], 28, "time_then_NCL_C_order"),
        3: ([2, 3, 4], 96, "time_then_NCDHW_C_order"),
    }[dimension]
    source_order = json.loads((source / "order.json").read_bytes())
    assert value["schema_version"] == "cnn-temporal-inference-metadata-v2"
    assert value["cnn_source_evidence"]["structure"]["component_definition"] == source_order["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
    assert value["geometry"]["spatial_shape"] == expected_shape
    assert value["inference"]["inputs"][0]["shape"] == ["batch", expected_width]
    assert value["inference"]["flatten_order"] == expected_layout
    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/cnn-temporal-inference-metadata-v2.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(value)
