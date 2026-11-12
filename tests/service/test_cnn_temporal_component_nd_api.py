"""Saved LSTM components keep the same public contract with 1D/3D sources."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_component_fresh import (  # noqa: F401
    test_saved_component_fresh_copy_and_owned_retry_keep_separate_orders,
    test_saved_component_fresh_copy_uses_real_spawned_nodes,
)
from tests.service.test_cnn_temporal_component_identity import (  # noqa: F401
    test_changed_definition_rejected_even_when_file_digest_is_consistent,
)
from tests.service.test_cnn_temporal_component_production import (  # noqa: F401
    test_custom_lstm_real_production_keeps_definition_in_public_card,
)
from tests.service.test_cnn_temporal_component_recovery import (  # noqa: F401
    saved_parameters,
    test_saved_component_recovers_durable_progress_without_repeating_updates,
)
from tests.service.test_cnn_temporal_nd_api import request_body as request_body
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_source import files


def test_saved_component_preflight_observes_nd_source_without_creating_run(trained_source, request_body):
    definition = saved_parameters(request_body)
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        jobs = client.get("/jobs").json()
        orders = client.get("/production-orders").json()
        response = client.post("/production-orders/validate", json=request_body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["submission_ready"], report
        shape = report["shape_validation"]
        assert shape["status"] == "passed", shape
        assert shape["source_evidence"][0]["weights_verified"]
        dimension = request_body["recipe_snapshot"]["metadata"]["cnn_temporal_data"]["spatial_dimension"]
        layers = shape["report"]["nodes"][0]["call"]["layers"]
        assert any(layer["operation"] == f"Conv{dimension}d" for layer in layers)
        assert shape["report"]["output_shapes"] == {"next_targets": ["B", 1]}
        assert shape["report"]["nodes"][1]["call"]["definition_sha256"] == definition["definition_sha256"]
        assert not shape["report"]["source_bindings"]["cnn"]["weights_verified"]
        assert client.get("/jobs").json() == jobs
        assert client.get("/production-orders").json() == orders
    assert files(trained_source) == before
