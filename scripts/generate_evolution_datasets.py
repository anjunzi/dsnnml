"""Generate small synthetic joint-training and controlled SAC API datasets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsnnml.domain.artifacts import ArtifactRef  # noqa: E402


def generate(directory, kind):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "data.npz"
    if kind == "joint":
        times = np.arange(40, dtype=np.float64) * .1
        np.savez(path, times=times, snapshots=np.stack([np.sin(times), np.cos(times), times * .1], axis=1)[:, :, None].astype(np.float32))
        component, port, output, contract = "JointTemporalField", "training_data", "predictions", "same-grid-temporal-v1"
        parameters = {"field_variables": ["pressure"], "point_ids": ["a", "b", "c"], "sequence_length": 3,
                      "n_modes": 2, "hidden_dims": [4], "decoder_hidden": 4, "epochs": 2}
    elif kind == "sac":
        np.savez(path, A=np.array([[.9]], dtype=np.float32), B=np.array([[.1]], dtype=np.float32),
                 train_initial_states=np.array([[-1.], [1.]], dtype=np.float32),
                 validation_initial_states=np.array([[-.8], [.8]], dtype=np.float32),
                 test_initial_states=np.array([[-.6], [.6]], dtype=np.float32))
        component, port, output, contract = "SACAgent", "environment", "policy", "offline-control-v1"
        parameters = {"episodes": 3, "horizon": 8, "batch_size": 4, "hidden": 8}
    else:
        raise ValueError("unknown synthetic dataset")
    artifact = ArtifactRef.from_local_file("synthetic-" + kind, path, kind="dataset", format="npz", metadata={"contract_id": contract})
    body = {"name": "Synthetic " + kind, "device": "cpu", "requested_delivery_format": "onnx",
            "recipe_snapshot": {"graph_id": kind + "-simulation-v1", "name": kind,
                "training_mode": "joint" if kind == "joint" else "staged", "output_node": "model",
                "nodes": [{"node_id": "model", "component": component, "kind": "neural_network", "trainable": True,
                           "input_ports": [port], "output_ports": [output], "parameters": parameters}], "edges": []},
            "data_bindings": {"model." + port: artifact.to_dict()}}
    (directory / "production_order.local.json").write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    return body


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["joint", "sac"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir, args.kind), ensure_ascii=False, indent=2))
