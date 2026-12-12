"""Tiny local LSTM request shared by snapshot and publication acceptance."""

import numpy as np
import pandas as pd


def snapshot_request(root, seed=0):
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
