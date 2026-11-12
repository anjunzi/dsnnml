"""Generate local synthetic TPE architecture requests; never submit or train."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from scripts.generate_cnn_nd_samples import arrays, parameters


def generate(directory, dimension=2, *, adaptive=False):
    if type(dimension) is not int or dimension not in (1, 2, 3) or type(adaptive) is not bool:
        raise ValueError("dimension must be 1/2/3 and adaptive must be boolean")
    params = parameters(dimension)
    definitions = []
    for index in range(16 if adaptive else 2):
        definition = copy.deepcopy(params["component_definition"])
        definition.pop("definition_sha256")
        definition["component_version"] = str(index + 1)
        definition["architecture"]["blocks"][0]["out_channels"] = 4 + 2 * index
        definitions.append(validate_cnn_definition(definition, require_digest=False))
    params.update(epochs=1, component_definition=definitions[0], hpo={
        "sampler": "tpe", "search_space": {"component_definition": definitions},
        "max_trials": 3 if adaptive else 2, "startup_trials": 2, "max_suggestions": 64,
        "max_reserved_epochs": 8, "timeout_seconds": 300, "seed": 7})
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    data_path = root / "grid_supervised.npz"
    with data_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays(dimension))
    artifact = ArtifactRef.from_local_file("cnn-tpe-architecture-demo", data_path, kind="dataset", format="npz",
        version="synthetic-1", metadata={"contract_id": "grid-supervised-v1",
        "input_variables": params["input_variables"], "output_variables": params["output_variables"]})
    mode = "adaptive" if adaptive else "startup"
    order = {"order_id": f"cnn-tpe-architecture-{dimension}d-{mode}", "name": "CNN完整架构候选最小验收",
        "device": "cpu", "requested_delivery_format": "onnx", "delivery_options": {},
        "recipe_snapshot": {"graph_id": "cnn-tpe-architecture-demo", "name": "CNN架构候选搜索",
            "training_mode": "staged", "output_node": "cnn",
            "nodes": [{"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": True,
                "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": params}], "edges": []},
        "data_bindings": {"cnn.training_data": artifact.to_dict()}}
    submission = {**order, "idempotency_key": "synthetic-architecture-1"}
    TPEOrderSubmit.model_validate(submission)
    prepare_tpe_order(order, root, "sample-check")
    for name, value in (("order.json", order), ("submit.json", submission), ("preflight.json", {"order": order})):
        with (root / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dimension", type=int, choices=[1, 2, 3], default=2)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    print(generate(args.output_dir, args.dimension, adaptive=args.adaptive))
