"""Runtime-only CNN requests and samples, shared with original CPU/HTTP tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from scripts.generate_cnn_temporal_sample import generate

OPTIONS = {"epochs": 3, "batch_size": 2, "lr": .001, "seed": 31, "hidden_dims": [4, 3], "dropout": .2}


def _recipe() -> dict:
    return {
        "graph_id": "cnn-grid-regression-v1",
        "name": "Synthetic supervised grid regression",
        "nodes": [
            {
                "node_id": "cnn",
                "component": "CNNFieldEncoder",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["predictions"],
                "parameters": {
                    "input_variables": ["pressure_grid", "temperature_grid"],
                    "output_variables": ["pressure_mean", "temperature_mean"],
                    "grid_height": 4,
                    "grid_width": 5,
                    "channels": [4, 8],
                    "kernel_size": 3,
                    "epochs": 2,
                    "batch_size": 3,
                    "lr": 0.001,
                    "seed": 42,
                },
            }
        ],
        "edges": [],
        "output_node": "cnn",
        "training_mode": "staged",
    }


def _request(path: Path) -> dict:
    return {
        "name": "CNN API integration",
        "recipe_snapshot": _recipe(),
        "data_bindings": {
            "cnn.training_data": {
                "artifact_id": "cnn-api-dataset-v1",
                "uri": path.as_uri(),
                "format": "npz",
                "kind": "dataset",
                "version": "synthetic-1",
                "metadata": {
                    "contract_id": "grid-supervised-v1",
                    "dataset_version": "synthetic-1",
                    "variable_units": {"pressure_mean": "Pa", "temperature_mean": "K"},
                },
            }
        },
        "requested_delivery_format": "onnx",
        "device": "cpu",
    }


def _data(path):
    rng = np.random.default_rng(31)
    arrays = {}
    for split, count in (("train", 9), ("validation", 5), ("test", 5)):
        grids = rng.normal(size=(count, 2, 3, 4)).astype(np.float32)
        grids = grids * np.array([2, 20], dtype=np.float32)[None, :, None, None]
        grids += np.array([10, 200], dtype=np.float32)[None, :, None, None]
        arrays[f"{split}_grids"] = grids
        arrays[f"{split}_targets"] = grids.mean(axis=(2, 3))
    np.savez_compressed(path, **arrays)
    return path


def body(tmp_path):
    return json.loads(generate(tmp_path / "temporal").read_text(encoding="utf-8"))


def recipe(job_id, identity, parameters):
    return {"graph_id": "cnn-temporal-demo", "name": "冻结CNN到LSTM", "training_mode": "staged", "output_node": "lstm",
        "nodes": [
            {"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": False,
             "input_ports": ["training_data"], "output_ports": ["features"],
             "parameters": {"source_job_id": job_id, "expected_source_identity": identity}},
            {"node_id": "lstm", "component": "LSTMBlackbox", "kind": "neural_network", "trainable": True,
             "input_ports": ["features"], "output_ports": ["predictions"], "parameters": {}}],
        "edges": [{"source_node": "cnn", "source_port": "features", "target_node": "lstm", "target_port": "features"}],
        "metadata": {"cnn_temporal_data": copy.deepcopy(parameters)}}


def cnn_request(api, source, root):
    request = body(root)
    response = api.post(f"/jobs/{source.name}/cnn-temporal-source/validate", json=request)
    assert response.status_code == 200 and response.json()["valid"], response.text
    graph = recipe(source.name, response.json()["report"]["source"]["source_identity"], request["parameters"])
    graph["nodes"][1]["parameters"] = dict(OPTIONS, epochs=1)
    return dict(name="CNN publication only", initialization_policy="fresh", recipe_snapshot=graph,
                data_bindings={"cnn.training_data": request["artifact"]}, device="cpu",
                requested_delivery_format="onnx",
                delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})

