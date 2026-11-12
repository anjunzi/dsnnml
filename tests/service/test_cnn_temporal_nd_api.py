"""Reuse public temporal acceptance for custom Conv1d and Conv3d sources.

Only tiny synthetic CPU jobs are created, under pytest-owned directories.
The imported tests deliberately share the same HTTP contract across dimensions.
"""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.generate_cnn_nd_samples import generate
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import (  # noqa: F401
    test_bad_public_request_does_not_queue,
    test_cancel_after_training_never_exposes_registered_artifacts,
    test_failed_run_download_gate_and_strict_retry,
    test_public_order_real_workers_card_model_and_idempotency,
    test_training_success_is_not_acceptance_or_release_approval,
)
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture(scope="module", params=[1, 3], ids=["conv1d", "conv3d"])
def sample(tmp_path_factory, request):
    return generate(tmp_path_factory.mktemp("temporal-nd-http") / "sample", request.param)


@pytest.fixture(scope="module")
def trained_source(sample):
    request = json.loads((sample / "production_order.json").read_text(encoding="utf-8"))
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    with TestClient(create_app(jobs_dir=sample.parent / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        info = _wait(client, job)
        assert info["status"] == "succeeded", info
    return sample.parent / "jobs" / job


@pytest.fixture
def request_body(trained_source, sample):
    request = json.loads((sample / "temporal_validation.json").read_text(encoding="utf-8"))
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        response = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
    assert report["valid"], report
    graph = recipe(trained_source.name, report["report"]["source"]["source_identity"], request["parameters"])
    graph["nodes"][1]["parameters"] = copy.deepcopy(OPTIONS)
    return {"name": "CNN ND temporal CPU acceptance", "recipe_snapshot": graph,
            "data_bindings": {"cnn.training_data": request["artifact"]}, "device": "cpu",
            "requested_delivery_format": "onnx",
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}}


def test_source_preview_rejects_other_spatial_dimension(trained_source, sample, tmp_path):
    original = json.loads((sample / "temporal_validation.json").read_text(encoding="utf-8"))
    other = 3 if original["parameters"]["spatial_dimension"] == 1 else 1
    wrong = generate(tmp_path / "other-dimension", other)
    request = json.loads((wrong / "temporal_validation.json").read_text(encoding="utf-8"))
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        before = client.get("/jobs").json()
        response = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=request)
        assert response.status_code == 200, response.text
        assert not response.json()["valid"], response.text
        assert client.get("/jobs").json() == before


def test_production_preflight_observes_actual_nd_source(trained_source, request_body):
    from tests.service.test_cnn_temporal_source import files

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
        params = request_body["recipe_snapshot"]["metadata"]["cnn_temporal_data"]
        dimension = params["spatial_dimension"]
        layers = shape["report"]["nodes"][0]["call"]["layers"]
        assert any(layer["operation"] == f"Conv{dimension}d" for layer in layers)
        assert shape["report"]["output_shapes"] == {"next_targets": ["B", len(params["target_variables"])]}
        assert not shape["report"]["source_bindings"]["cnn"]["weights_verified"]
        assert client.get("/jobs").json() == jobs
        assert client.get("/production-orders").json() == orders
    assert files(trained_source) == before
