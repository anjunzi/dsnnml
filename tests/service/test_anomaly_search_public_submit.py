"""Actual public search: two candidates, one epoch each, CPU only."""

import hashlib
import json
import os
from copy import deepcopy

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.transformer_architecture import (
    STRUCTURAL_FIELDS,
    validate_transformer_definition,
)
from dsnnml.models.transformer_anomaly import TransformerAnomalyConfig, TransformerAnomalyDetector
from dsnnml.service.app import create_app
from tests.domain.test_transformer_architecture import draft
from tests.service.test_anomaly_api import _dataset, _request


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
@pytest.mark.parametrize("custom", [False, True], ids=["preset", "custom-definitions"])
def test_public_new_search_runs_once_and_declares_conditional_recovery(tmp_path, custom):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(123).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="public-search", idempotency_key="public-search")
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, batch_size=16,
        hpo=dict(search_space={"lr": [.001, .002]}, max_trials=2, timeout_seconds=30, seed=42))
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if custom:
        for key in STRUCTURAL_FIELDS:
            parameters.pop(key, None)
        first = validate_transformer_definition(draft(), require_digest=False)
        wider = draft()
        wider["component_id"] = "custom:transformer-wider"
        wider["architecture"]["d_model"] = 16
        second = validate_transformer_definition(wider, require_digest=False)
        parameters["component_definition"] = first
        parameters["hpo"]["search_space"] = {"component_definition": [first, second]}
    original_parameters = deepcopy(parameters)
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        graph = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]}).json()
        assert graph["production_ready"] is True, graph
        retry = next(mode for mode in graph["training_capabilities"]["modes"] if mode["operation"] == "retry")
        assert retry["status"] == "conditional"
        assert graph["training_capabilities"]["recovery"]["nodes"][0]["granularities"] == ["completed_candidate", "candidate_epoch"]
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        identifier = response.json()["job_id"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures.get(identifier)
        if future is not None:
            future.result(timeout=45)
        actual = manager._orders.get_run(identifier)
        assert actual["status"] == "succeeded", actual.get("error")
        assert actual["summary"]["hpo"]["reserved_epochs"] == 2
        if custom:
            report = actual["summary"]["hpo"]
            definitions = [trial["parameters"]["component_definition"] for trial in report["trials"]]
            assert {item["definition_sha256"] for item in definitions} == {
                first["definition_sha256"], second["definition_sha256"]}
            assert all(not set(STRUCTURAL_FIELDS) & set(trial["parameters"]) for trial in report["trials"])
            selected = report["trials"][report["selected_trial"] - 1]
            definition = selected["parameters"]["component_definition"]
            workspace = manager.jobs_dir / identifier
            snapshot = torch.load(workspace / "anomaly/transformer_anomaly.pt", map_location="cpu", weights_only=True)
            assert snapshot["config"]["component_definition"] == definition
            card = json.loads((workspace / "anomaly/card.json").read_text(encoding="utf-8"))
            assert card["training"]["hpo"] == report
            config_values = {key: value for key, value in snapshot["config"].items() if key != "component_definition"}
            model = TransformerAnomalyDetector(TransformerAnomalyConfig(**config_values))
            model.load_state_dict(snapshot["state_dict"], strict=True)
            model.eval()
            session = ort.InferenceSession(str(workspace / "onnx/blackbox_step.onnx"), providers=["CPUExecutionProvider"])
            for count in (1, 3):
                windows = arrays["test_windows"][-count:]
                normalized = (torch.as_tensor(windows) - snapshot["normalization_mean"]) / snapshot["normalization_scale"]
                with torch.no_grad():
                    expected_scores = model.anomaly_score(normalized).numpy()
                actual_scores = session.run(None, {"windows": windows.reshape(count, -1)})[0]
                assert actual_scores.shape == (count, 2)
                np.testing.assert_allclose(actual_scores[:, 0], expected_scores, rtol=2e-5, atol=2e-5)
                np.testing.assert_array_equal(actual_scores[:, 1], expected_scores > snapshot["threshold"])
                np.testing.assert_array_equal(actual_scores[:, 1], actual_scores[:, 0] > snapshot["threshold"])
        assert parameters == original_parameters
        assert (manager.jobs_dir / identifier / "onnx/blackbox_step.onnx").is_file()
        repeat = client.post("/production-orders", json=body)
        assert repeat.status_code == 202 and repeat.json()["job_id"] == identifier
        assert manager._orders.get_run(identifier) == actual


@pytest.mark.parametrize("problem", ["idempotency", "contract", "checksum", "validation", "options"])
def test_public_search_rejects_incomplete_admission_without_run(tmp_path, monkeypatch, problem):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    if problem != "validation":
        arrays["validation_windows"] = np.zeros((3, 8, 3), dtype=np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="rejected-search", idempotency_key="rejected-search")
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = dict(
        search_space={"lr": [.001]}, max_trials=1, timeout_seconds=30, seed=42)
    if problem == "idempotency":
        body.pop("idempotency_key")
    elif problem == "contract":
        artifact["metadata"]["contract_id"] = "window-anomaly-v1"
    elif problem == "checksum":
        artifact.pop("checksum")
    elif problem == "options":
        body["delivery_options"] = {"onnx_simplify": False}
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        def forbidden(*args, **kwargs):
            raise AssertionError("invalid search cannot enqueue")
        monkeypatch.setattr(app.state.manager._pool, "submit", forbidden)
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.manager._orders.get("rejected-search") is None
