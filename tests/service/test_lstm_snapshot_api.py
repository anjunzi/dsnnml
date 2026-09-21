import copy
import hashlib
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.inference import InferenceEngine
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait


def _request(root, seed=0):
    time = np.linspace(0, 8, 160)
    speed, fuel = 100 + 10 * np.sin(time), 2 + np.cos(time)
    path = root / "windows.parquet"
    pd.DataFrame({"speed": speed, "fuel": fuel, "thrust": .3 * speed + 2 * fuel}).to_parquet(path)
    return {"name": "LSTM native snapshot", "recipe_snapshot": {
        "graph_id": "lstm-native-snapshot", "name": "LSTM", "nodes": [{
            "node_id": "network", "component": "LSTMBlackbox", "kind": "neural_network", "trainable": True,
            "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": {
                "input_variables": ["speed", "fuel"], "output_variables": ["thrust"],
                "hidden_dims": [8, 4], "seq_len": 8, "stride": 2, "dropout": 0.0,
                "epochs": 2, "batch_size": 8, "lr": .001, "seed": seed,
            }}], "output_node": "network"}, "data_bindings": {"network.training_data": {
                "artifact_id": "lstm-windows", "uri": path.as_uri(), "format": "parquet", "kind": "dataset"}},
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "requested_delivery_format": "onnx"}


def _submit(client, request):
    response = client.post("/production-orders", json=request)
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    result = _wait(client, job)
    assert result["status"] == "succeeded", result.get("error")
    return job, result


def test_completed_pre_snapshot_stage_cannot_bypass_current_snapshot_contract(tmp_path):
    from dataclasses import replace

    from dsnnml.service.node_runner import (
        NodeExecutionContext,
        NodeExecutionEnvelope,
        NodeExecutionResult,
    )
    from dsnnml.service.stage_manifest import StageManifestStore, stage_fingerprint
    from tests.service.test_anomaly_cache_version import _job_context

    request = _request(tmp_path)
    workspace = tmp_path / "run"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    first = _job_context(workspace, request)
    runner(first)
    store = StageManifestStore(workspace / "stages")
    manifest = store.list()[0]
    envelope = NodeExecutionEnvelope.from_dict(manifest["execution_envelope"])
    old_fingerprint = stage_fingerprint(
        first.extra["execution_profile"], "LSTMBlackbox", node_id=envelope.node_id,
        inputs=envelope.inputs, execution_parameters={"__graph_process_contract__": "1.0"},
        config_digest=first.extra["config_digest"],
    )
    envelope = replace(envelope, execution_fingerprint=old_fingerprint)
    old_context = NodeExecutionContext(component=envelope.component, node_id=envelope.node_id,
                                        stage_id=envelope.stage_id, inputs=envelope.inputs,
                                        execution_fingerprint=old_fingerprint, envelope=envelope)
    old_result = NodeExecutionResult.from_transport_dict(manifest)
    old_result.artifacts.pop("native_snapshot", None)
    store.started(old_context)
    store.succeeded(old_context, old_result)
    assert store.restore(old_context) is not None
    runner(_job_context(workspace, request))
    current = store.list()[0]
    assert current["execution_fingerprint"] != old_fingerprint
    assert "native_snapshot" in current["artifact_integrity"]
    assert current["cache_validation"]["status"] == "miss"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_native_snapshot_matches_best_weights_and_exported_stateful_onnx(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    request = _request(tmp_path, seed=19)
    request["device"] = device
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        job, result = _submit(client, request)
        path = Path(result["summary"]["native_snapshot"])
        assert path == jobs / job / "lstm" / "lstm_blackbox.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        assert payload["component"] == "LSTMBlackbox"
        assert payload["dataset_fingerprint"]["kind"] == "lstm-window-tensors-v1"
        assert payload["preprocessing"]["stride"] == 2
        assert payload["model_config"]["input_variables"] == ["speed", "fuel"]
        best = torch.load(jobs / job / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(best[key], value) for key, value in payload["state_dict"].items())
        stage = client.get(f"/jobs/{job}/stages").json()[0]
        assert stage["execution_runtime"]["executor"] == "node_process"
        assert stage["artifact_integrity"]["native_snapshot"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        card = client.get(f"/jobs/{job}/card").json()
        assert card["artifacts"]["native_snapshot"] == str(path)
        assert card["training"]["seed"] == 19
        config = copy.deepcopy(payload["model_config"])
        assert config.pop("attention_enabled") is False
        model = LSTMBlackbox(LSTMBlackboxConfig(**config)).eval()
        model.load_state_dict(payload["state_dict"])
        engine = InferenceEngine()
        onnx.checker.check_model(str(jobs / job / "onnx" / "blackbox_step.onnx"))
        engine.register_model("lstm", str(jobs / job / "onnx" / "blackbox_step.onnx"))
        session = engine.create_session("lstm")
        state = model.init_inference_state(torch.device("cpu"))
        with torch.no_grad():
            for row in ([100., 2.], [101., 2.1], [99., 1.9]):
                expected, state = model.step(torch.tensor([row], dtype=torch.float32), state)
                actual, _ = engine.step(session.session_id, np.asarray(row, dtype=np.float32))
                np.testing.assert_allclose(actual, expected.numpy().reshape(-1), rtol=1e-4, atol=1e-4)
        engine.close_session(session.session_id)
        # File prerequisites are not complete candidate eligibility.
        report = client.get(f"/jobs/{job}/candidate-parent-validation").json()
        assert report["eligible"] and report["parent_eligibility"] == "not_fully_evaluated"


def test_seed_controls_new_training_and_omission_preserves_zero_default(tmp_path):
    request = _request(tmp_path)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        states = []
        for seed in (None, 0, 9):
            body = copy.deepcopy(request)
            parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
            if seed is None:
                parameters.pop("seed")
            else:
                parameters["seed"] = seed
            _, result = _submit(client, body)
            states.append(torch.load(result["summary"]["native_snapshot"], map_location="cpu", weights_only=True)["state_dict"])
        assert all(torch.equal(states[0][key], value) for key, value in states[1].items())
        assert any(not torch.equal(states[0][key], value) for key, value in states[2].items())
