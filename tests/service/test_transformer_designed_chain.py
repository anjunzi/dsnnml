"""Minimal synthetic CPU acceptance; reuses the established anomaly lifecycle assertions."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.transformer_architecture import (
    STRUCTURAL_FIELDS,
    validate_transformer_definition,
)
from dsnnml.service.app import create_app
from tests.domain.test_transformer_architecture import draft
from tests.service import test_anomaly_api as ordinary
from tests.service import test_anomaly_candidate_api as candidates
from tests.service import test_anomaly_resume_api as recovery

_original_request = ordinary._request


def request(path):
    body = _original_request(path)
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    for field in STRUCTURAL_FIELDS:
        params.pop(field, None)
    params["component_definition"] = validate_transformer_definition(draft(), require_digest=False)
    body["device"] = "cpu"
    return body


def test_custom_cpu_export_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr(ordinary, "_request", request)
    ordinary.test_anomaly_production_api_exports_predictions_matching_holdout_metrics(tmp_path)


def test_custom_cpu_candidate_assessment_and_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "_request", request)
    candidates.test_preview_candidate_assessment_idempotency_and_retrain(tmp_path, "cpu")


def test_custom_cpu_candidate_epoch_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "_request", request)
    candidates.test_new_candidate_does_not_restore_other_candidate_but_retry_restores_own_epoch(tmp_path, monkeypatch, "cpu")


def test_custom_cpu_ordinary_epoch_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(recovery, "_request", request)
    recovery.test_retry_prefers_its_own_epoch_source_over_a_newer_global_candidate(tmp_path, monkeypatch)


def test_design_is_read_only(tmp_path, monkeypatch):
    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector

    def forbidden(*args, **kwargs):
        raise AssertionError("planning must not construct model")

    monkeypatch.setattr(TransformerAnomalyDetector, "__init__", forbidden)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        catalog = client.get("/capabilities/component-designs").json()["definitions"]
        assert any(x["base_component"] == "TransformerAnomalyDetector" for x in catalog)
        response = client.post("/component-definitions/validate", json={"definition": draft()})
        assert response.json()["valid"], response.text
        definition = response.json()["definition"]
        response = client.post("/component-definitions/transformer/plan", json={
            "definition": definition, "n_sensors": 3, "seq_len": 8})
        assert response.json()["valid"], response.text
        assert response.json()["persisted"] is False
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("field,value", [("d_model", 8), ("hpo", {}), ("max_len", 16)])
def test_conflicting_structure_rejected_before_job(tmp_path, field, value):
    body = request(tmp_path / "missing.npz")
    body["recipe_snapshot"]["nodes"][0]["parameters"][field] = value
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("mutation", ["gpu", "digest", "window"])
def test_invalid_custom_request_is_not_admitted(tmp_path, mutation):
    body = request(tmp_path / "missing.npz")
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if mutation == "gpu":
        body["device"] = "cuda"
    elif mutation == "digest":
        params["component_definition"]["definition_sha256"] = "0" * 64
    else:
        params["seq_len"] = 17
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
