"""Tiny 1D/3D CNN datasets and API requests; generation never starts training."""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.domain.cnn_geometry import AXIS_FIELDS

SHAPES = {1: (7,), 2: (3, 4), 3: (2, 3, 4)}


def parameters(dimension):
    definition = {"schema_version": "1.0", "component_id": f"custom:cnn{dimension}d-demo",
        "component_version": "1", "display_name": "一维CNN" if dimension == 1 else "三维CNN" if dimension == 3 else "二维CNN",
        "base_component": "CNNFieldEncoder", "architecture": {"contract": "cnn-sequential-v1",
            "spatial_dimension": dimension, "global_pool": "avg", "blocks": [
                {"out_channels": 4, "kernel_size": [3] * dimension, "batch_norm": True, "activation": "relu"},
                {"out_channels": 6, "kernel_size": 1, "batch_norm": False, "activation": "tanh"}],
            "head": {"hidden_dims": [5], "activation": "relu", "dropout": .2}}}
    return {"component_definition": validate_cnn_definition(definition, require_digest=False),
        "input_variables": ["temperature", "pressure"], "output_variables": ["mean_temperature", "mean_pressure"],
        **dict(zip(AXIS_FIELDS[dimension], SHAPES[dimension])), "epochs": 2, "batch_size": 4, "lr": .001, "seed": 31}


def arrays(dimension):
    rng = np.random.default_rng(31)
    result = {}
    shape = SHAPES[dimension]
    for split, count in (("train", 9), ("validation", 5), ("test", 5)):
        grids = rng.normal(size=(count, 2, *shape)).astype(np.float32)
        grids *= np.array([2, 20], dtype=np.float32).reshape(1, 2, *([1] * dimension))
        grids += np.array([10, 200], dtype=np.float32).reshape(1, 2, *([1] * dimension))
        result[split + "_grids"] = grids
        result[split + "_targets"] = grids.mean(axis=tuple(range(2, dimension + 2)))
    return result


def temporal_arrays(dimension):
    shape = SHAPES[dimension]
    rng = np.random.default_rng(73)
    grids = rng.normal(size=(18, 2, *shape)).astype(np.float32)
    return {"grids": grids, "targets": grids[:, 0].mean(axis=tuple(range(1, dimension + 1)))[:, None],
        "times": np.arange(18, dtype=np.float64) * .5, "trajectory_ids": np.zeros(18, dtype=np.int64),
        "split": np.array([0] * 8 + [1] * 5 + [2] * 5, dtype=np.uint8)}


def generate(directory, dimension):
    if dimension not in (1, 3):
        raise ValueError("choose dimension 1 or 3")
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    params = parameters(dimension)
    path = root / "grid_supervised.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays(dimension))
    ref = ArtifactRef.from_local_file(f"cnn-{dimension}d-demo", path, kind="dataset", format="npz", version="synthetic-1",
        metadata={"contract_id": "grid-supervised-v1", "dataset_version": "synthetic-1",
                  "input_variables": params["input_variables"], "output_variables": params["output_variables"]})
    request = {"name": f"CNN {dimension}D 最小CPU验收", "device": "cpu", "requested_delivery_format": "onnx",
        "recipe_snapshot": {"graph_id": f"cnn-{dimension}d-demo", "name": "CNN ND独立训练", "training_mode": "staged", "output_node": "cnn",
            "nodes": [{"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": True,
                       "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": params}], "edges": []},
        "data_bindings": {"cnn.training_data": ref.to_dict()}}
    sequence = root / "grid_sequence.npz"
    with sequence.open("xb") as stream:
        np.savez_compressed(stream, **temporal_arrays(dimension))
    temporal = {"spatial_dimension": dimension, **dict(zip(AXIS_FIELDS[dimension], SHAPES[dimension])),
        "input_variables": params["input_variables"], "target_variables": ["next_temperature"],
        "sequence_length": 2, "stride": 1, "sample_period_seconds": .5}
    sequence_ref = ArtifactRef.from_local_file(f"cnn-{dimension}d-temporal-demo", sequence, kind="dataset", format="npz", version="synthetic-1",
        metadata={"contract_id": "cnn-grid-sequence-v1", "input_variables": temporal["input_variables"],
                  "target_variables": temporal["target_variables"]})
    for name, value in (("production_order.json", request), ("component_definition.json", params["component_definition"]),
                        ("temporal_validation.json", {"artifact": sequence_ref.to_dict(), "parameters": temporal})):
        with (root / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, choices=[1, 3], required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(generate(args.output_dir, args.dimension))
