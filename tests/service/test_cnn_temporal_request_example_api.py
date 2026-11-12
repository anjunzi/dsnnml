"""Portable generated requests are exercised against real sources and HTTP."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.prepare_cnn_temporal_requests import build_requests
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_component_recovery import downloaded_prediction
from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_source import files


def test_generated_order_from_real_preview_and_saved_definition_completes(trained_source, sample):
    validation = json.loads((sample / "temporal_validation.json").read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    draft = json.loads((root / "examples/cnn_temporal_preflight/lstm_component_draft.json").read_text(encoding="utf-8"))
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        jobs, orders = client.get("/jobs").json(), client.get("/production-orders").json()
        definition_result = client.post("/component-definitions/validate", json={"definition": draft})
        assert definition_result.status_code == 200 and definition_result.json()["valid"], definition_result.text
        definition = definition_result.json()["definition"]
        source_result = client.post("/jobs/" + trained_source.name + "/cnn-temporal-source/validate", json=validation)
        assert source_result.status_code == 200 and source_result.json()["valid"], source_result.text
        requests = build_requests(validation, source_result.json(), definition)
        graph_result = client.post("/jobs/" + trained_source.name + "/cnn-temporal-graph/validate",
                                   json=requests["source-graph-validation.json"])
        assert graph_result.status_code == 200 and graph_result.json()["valid"], graph_result.text
        preview = client.post("/production-orders/validate", json=requests["production-order.json"])
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        assert client.get("/jobs").json() == jobs and client.get("/production-orders").json() == orders
        submitted = client.post("/production-orders", json=requests["production-order.json"])
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        result = _wait(client, job)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + job + "/card").json()
        assert card["extra"]["training_parameters"]["component_definition"] == definition
        assert card["training"]["resumed_from_epoch"] == 0
        assert downloaded_prediction(client, job).shape == (2, 1)
        replay = client.post("/production-orders", json=requests["production-order.json"])
        assert replay.status_code == 202 and replay.json()["job_id"] == job, replay.text
    assert files(trained_source) == before
