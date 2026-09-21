from __future__ import annotations

import copy
import time

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_temporal_field_execution import source


def recipe():
    return {
        "graph_id": "same-grid-temporal-staged-v1",
        "name": "Same-grid temporal predictor",
        "training_mode": "staged",
        "output_node": "decoder",
        "metadata": {
            "temporal_data": {
                "field_variables": ["pressure"],
                "point_ids": ["a", "b", "c"],
                "sequence_length": 3,
            }
        },
        "nodes": [
            {
                "node_id": "pod",
                "component": "PODReducer",
                "kind": "reduction",
                "trainable": False,
                "input_ports": ["snapshots"],
                "output_ports": ["coefficients"],
                "parameters": {"n_modes": 2},
            },
            {
                "node_id": "network",
                "component": "LSTMBlackbox",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["coefficients"],
                "output_ports": ["predicted_coefficients"],
                "parameters": {"hidden_dims": [4], "epochs": 2},
            },
            {
                "node_id": "decoder",
                "component": "PODDecoder",
                "kind": "reconstruction",
                "trainable": False,
                "input_ports": ["coefficients"],
                "output_ports": ["reconstructed_field"],
                "parameters": {},
            },
        ],
        "edges": [
            {
                "source_node": "pod",
                "source_port": "coefficients",
                "target_node": "network",
                "target_port": "coefficients",
            },
            {
                "source_node": "network",
                "source_port": "predicted_coefficients",
                "target_node": "decoder",
                "target_port": "coefficients",
            },
        ],
    }


def wait(client, job_id):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        info = client.get("/jobs/" + job_id).json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.05)
    raise TimeoutError(job_id)


def test_api_two_runs_have_independent_artifacts(tmp_path):
    data = source(tmp_path)
    body = {
        "name": "temporal API",
        "recipe_snapshot": recipe(),
        "data_bindings": {"pod.snapshots": data.to_dict()},
        "device": "cpu",
        "requested_delivery_format": "onnx",
    }
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        validated = client.post("/model-graphs/validate", json={"graph": recipe()}).json()
        assert validated["production_ready"] is True, validated
        assert validated["execution_shape"] == "same_grid_temporal_v1"
        ids = []
        for _ in range(2):
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            ids.append(response.json()["job_id"])
        assert ids[0] != ids[1]
        for job_id in ids:
            info = wait(client, job_id)
            assert info["status"] == "succeeded", info.get("error")
            assert info["acceptance_status"] == "not_requested"
            stages = client.get(f"/jobs/{job_id}/stages").json()
            assert len(stages) == 3
            assert all(row["execution_runtime"]["executor"] == "node_process" for row in stages)
            response = client.get(f"/jobs/{job_id}/model")
            assert response.status_code == 200, response.text
            onnx.checker.check_model(onnx.load_from_string(response.content))
            card = client.get(f"/jobs/{job_id}/card").json()
            assert card["job_id"] == job_id
            assert card["model_contract"]["execution_shape"] == "same_grid_temporal_v1"
            assert card["training"]["resume_supported"] is False
            # Exercise the controlled reader against real process-produced stage
            # manifests, not only handcrafted locator fixtures. Public candidate
            # admission for this recipe remains closed.
            import hashlib
            from pathlib import Path

            from dsnnml.domain.model_graph import ModelGraph
            from dsnnml.service.temporal_parent import read_temporal_parent

            stage = next(row for row in stages if row["component"] == "LSTMBlackbox")
            native = Path(stage["artifacts"]["checkpoint"])
            spec = {"parent_job_id": job_id, "reason": "internal parent proof",
                    "checkpoint_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                    "model_sha256": hashlib.sha256(response.content).hexdigest()}
            fit, evidence = read_temporal_parent(tmp_path / "jobs" / job_id, spec, ModelGraph.from_dict(recipe()))
            assert fit.model.sequence_length == 3
            assert evidence["window_plans"]["train"]["stop"] == 28
            from tests.contracts.test_file_contracts import _load_schema, _validate

            _validate(_load_schema("model-card.schema.json"), card)
            assert client.get(f"/jobs/{job_id}/bundle").status_code == 404


@pytest.mark.parametrize(
    "mutation", ["missing_data", "bad_window", "unknown_parameter", "wrong_ports", "joint"]
)
def test_invalid_temporal_graph_not_production_ready(tmp_path, mutation):
    graph = copy.deepcopy(recipe())
    if mutation == "missing_data":
        graph["metadata"] = {}
    elif mutation == "bad_window":
        graph["metadata"]["temporal_data"]["sequence_length"] = True
    elif mutation == "unknown_parameter":
        graph["nodes"][1]["parameters"]["attention_heads"] = 4
    elif mutation == "wrong_ports":
        graph["nodes"][0]["input_ports"] = ["training_data"]
    else:
        graph["training_mode"] = "joint"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-graphs/validate", json={"graph": graph})
        assert response.status_code == 200, response.text
        assert response.json()["production_ready"] is False


@pytest.mark.parametrize(
    "extra", [{"overrides": {"epochs": 3}}, {"requested_delivery_format": "fmu"}]
)
def test_unsupported_temporal_order_does_not_create_run(tmp_path, extra):
    body = {
        "name": "reject",
        "recipe_snapshot": recipe(),
        "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()},
        **extra,
    }
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_failed_decoder_retry_reuses_completed_stages(tmp_path, monkeypatch):
    import torch

    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    from dsnnml.service.runner import DefaultJobRunner
    from dsnnml.service.temporal_field_execution import execute_temporal_node

    data = source(tmp_path)
    body = {
        "name": "retry temporal",
        "recipe_snapshot": recipe(),
        "data_bindings": {"pod.snapshots": data.to_dict()},
    }
    registry = NodeRunnerRegistry()
    for component in ("PODReducer", "LSTMBlackbox", "PODDecoder"):
        registry.register(FunctionNodeRunner(component, execute_temporal_node))
    original = torch.onnx.export
    failures = []

    def fail_once(*args, **kwargs):
        if not failures:
            failures.append(True)
            raise RuntimeError("injected decoder export failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", fail_once)
    with TestClient(
        create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    ) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        assert client.get(f"/jobs/{first}/model").status_code == 409
        retry = client.post(f"/jobs/{first}/retry", json={"reason": "export available"})
        assert retry.status_code == 202, retry.text
        second = retry.json()["job_id"]
        status = wait(client, second)
        assert status["status"] == "succeeded", status.get("error")
        assert status["summary"]["stages"][0]["cache_hit"] is True
        assert status["summary"]["stages"][1]["cache_hit"] is True
        card = client.get(f"/jobs/{second}/card").json()
        assert card["job_id"] == second != first


@pytest.mark.parametrize(
    "mutation", ["valid", "missing_checksum", "wrong_contract", "missing_parameters", "corrupt_zip"]
)
def test_temporal_dataset_preflight(tmp_path, mutation):
    data = source(tmp_path).to_dict()
    parameters = recipe()["metadata"]["temporal_data"]
    if mutation == "missing_checksum":
        data.pop("checksum")
    elif mutation == "wrong_contract":
        data["metadata"] = {"contract_id": "grid-supervised-v1"}
    elif mutation == "missing_parameters":
        parameters = {}
    elif mutation == "corrupt_zip":
        import hashlib

        path = tmp_path / "broken.npz"
        path.write_bytes(b"not a zip archive")
        data.update(
            uri=path.as_uri(), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        )
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post(
            "/datasets/validate",
            json={
                "contract_id": "same-grid-temporal-v1",
                "artifact": data,
                "parameters": parameters,
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is (mutation == "valid")
        assert client.get("/jobs").json()["jobs"] == []
