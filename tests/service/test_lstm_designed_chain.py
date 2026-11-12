"""Authorized minimal CPU acceptance for custom LSTM, using existing lifecycle tests."""

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.inference.engine import InferenceEngine
from dsnnml.models.lstm_designed import build_designed_lstm
from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.logger import TrainingLogger
from tests.domain.test_lstm_architecture import draft
from tests.service import test_lstm_candidate_api as candidates
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_snapshot_api import _request, _submit


def request(root, **kwargs):
    value = _request(root, **kwargs)
    params = value["recipe_snapshot"]["nodes"][0]["parameters"]
    params.pop("hidden_dims")
    params.pop("dropout")
    params["component_definition"] = validate_lstm_definition(draft(), require_digest=False)
    value["device"] = "cpu"
    return value


def test_custom_cpu_candidate_assessment_and_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "_request", request)
    candidates.test_lstm_parent_preview_candidate_assessment_and_retrain_chain(tmp_path, "cpu")


def test_custom_cpu_candidate_epoch_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "_request", request)
    candidates.test_candidate_new_orders_do_not_resume_other_orders_but_retry_own_epoch(tmp_path, monkeypatch, "cpu")


def test_custom_cpu_snapshot_and_stateful_onnx(tmp_path):
    body = request(tmp_path, seed=19)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        job, result = _submit(client, body)
        payload = torch.load(result["summary"]["native_snapshot"], map_location="cpu", weights_only=True)
        config = payload["model_config"]
        assert config["component_definition"] == body["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
        model = build_designed_lstm(config["component_definition"], input_variables=config["input_variables"],
            output_variables=config["output_variables"], seq_len=config["seq_len"]).eval()
        model.load_state_dict(payload["state_dict"])
        engine = InferenceEngine()
        engine.register_model("custom", str(tmp_path / "jobs" / job / "onnx/blackbox_step.onnx"))
        session = engine.create_session("custom")
        try:
            state = model.init_inference_state(torch.device("cpu"))
            with torch.no_grad():
                for row in ([100., 2.], [101., 2.1], [99., 1.9]):
                    expected, state = model.step(torch.tensor([row]), state)
                    actual, _ = engine.step(session.session_id, np.asarray(row, dtype=np.float32))
                    np.testing.assert_allclose(actual, expected.numpy().reshape(-1), rtol=1e-4, atol=1e-4)
        finally:
            engine.close_session(session.session_id)
        assert client.get(f"/jobs/{job}/model").status_code == 200


@pytest.mark.parametrize("field,value", [("hidden_dims", [8, 4]), ("dropout", 0), ("attention_heads", 4), ("hpo", {})])
def test_conflicting_structure_is_rejected_before_job(tmp_path, field, value):
    body = request(tmp_path)
    body["recipe_snapshot"]["nodes"][0]["parameters"][field] = value
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_custom_cpu_ordinary_epoch_retry(tmp_path, monkeypatch):
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    original = TrainingLogger.epoch

    def fail(self, record):
        if record["epoch"] == 2:
            raise RuntimeError("custom LSTM injected ordinary failure")
        return original(self, record)

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        monkeypatch.setattr(TrainingLogger, "epoch", fail)
        response = client.post("/production-orders", json=request(tmp_path))
        assert response.status_code == 202, response.text
        failed = response.json()["job_id"]
        assert _wait(client, failed)["status"] == "failed"
        monkeypatch.setattr(TrainingLogger, "epoch", original)
        response = client.post(f"/jobs/{failed}/retry", json={})
        assert response.status_code == 202, response.text
        restored = _wait(client, response.json()["job_id"])
        assert restored["status"] == "succeeded", restored.get("error")
        assert restored["summary"]["resumed_from_epoch"] == 1
        payload = torch.load(restored["summary"]["native_snapshot"], map_location="cpu", weights_only=True)
        assert payload["model_config"]["component_definition"]["component_id"] == "custom:lstm-small"


@pytest.mark.parametrize("mutation", ["pinn", "gpu", "digest"])
def test_custom_restricted_scope_rejected_without_training(tmp_path, mutation):
    body = request(tmp_path)
    if mutation == "gpu":
        body["device"] = "cuda:0"
    elif mutation == "digest":
        body["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]["component_version"] = "2"
    else:
        body["recipe_snapshot"]["nodes"].append({"node_id": "physics", "component": "PINNConstraint",
            "kind": "physics_constraint", "parameters": {"target_node": "network", "equations": ["mass_conservation"]}})
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
