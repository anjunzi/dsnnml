"""Generate synthetic classifier input only: no download, training or overwrite."""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef


def generate(directory):
    root = Path(directory).absolute()
    root.mkdir(parents=True, exist_ok=False)
    root = root.resolve(strict=True)
    # Integer patterns are invented here. Indices are synthetic slots, not
    # evidence of a relationship with any official CIFAR training image.
    sample = np.arange(1000, dtype=np.int32)[:, None, None, None]
    channel = np.arange(3, dtype=np.int32)[None, :, None, None]
    row = np.arange(32, dtype=np.int32)[None, None, :, None]
    column = np.arange(32, dtype=np.int32)[None, None, None, :]
    images = ((3 * sample + 29 * channel + 7 * row + 11 * column) % 256).astype(np.uint8)
    path = root / "images.npz"
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, images=images, labels=np.repeat(np.arange(100, dtype=np.int64), 10),
            source_indices=np.arange(1000, dtype=np.int32),
            split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100),
        )
    artifact = ArtifactRef.from_local_file(
        "synthetic-image-classifier-v1", path, kind="dataset", format="npz", version="synthetic-1",
        metadata={"contract_id": "cifar100-train-subset-v1", "synthetic": True,
                  "source_provenance_verified": False, "generator": "integer-image-pattern-v1",
                  "source_indices_semantics": "synthetic slots, not official CIFAR provenance"},
    )
    order = {
        "name": "Synthetic image classifier smoke only", "device": "cpu", "initialization_policy": "fresh",
        "requested_delivery_format": "onnx",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "recipe_snapshot": {
            "graph_id": "synthetic-image-classifier-v1", "name": "Synthetic ResNet18",
            "training_mode": "staged", "output_node": "image", "edges": [],
            "nodes": [{"node_id": "image", "component": "ResNet18ImageClassifier", "kind": "neural_network",
                       "trainable": True, "input_ports": ["training_data"], "output_ports": ["predictions"],
                       "parameters": {"epochs": 1, "batch_size": 32, "lr": .01, "seed": 31}}],
        },
        "data_bindings": {"image.training_data": artifact.to_dict()},
    }
    with (root / "production_order.json").open("x", encoding="utf-8") as stream:
        json.dump(order, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(generate(parser.parse_args().output_dir))
