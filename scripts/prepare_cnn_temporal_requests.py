"""Build fixed CNN/saved-LSTM requests from a real preview; never train or submit."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_temporal import CONTRACT, temporal_parameters
from dsnnml.domain.cnn_temporal_graph import validate_cnn_temporal_graph


def build_requests(validation_request, source_validation, component_definition):
    """Check transport consistency, not the authenticity/currentness of a preview."""
    if not isinstance(validation_request, dict) or set(validation_request) != {"artifact", "parameters"}:
        raise ValueError("provide the original artifact/parameters source-validation request")
    if (not isinstance(source_validation, dict) or source_validation.get("valid") is not True
            or source_validation.get("production_training_supported") is not True
            or source_validation.get("error_items") != []):
        raise ValueError("source preview must be valid and have no errors")
    report = source_validation.get("report")
    if not isinstance(report, dict) or not all(isinstance(report.get(key), dict) for key in ("source", "data")):
        raise ValueError("source preview must contain source and data observations")
    source, data = report["source"], report["data"]
    if source.get("source_weights_verified") is not True or source.get("production_training_supported") is not True:
        raise ValueError("source preview did not verify a supported CNN")
    ref = ArtifactRef.from_value(validation_request["artifact"])
    params = temporal_parameters(validation_request["parameters"])
    if (ref.kind != "dataset" or ref.format != "npz" or not ref.version.strip()
            or not ref.checksum or ref.metadata.get("contract_id") != CONTRACT
            or any(ref.metadata.get(key) != params[key] for key in ("input_variables", "target_variables"))):
        raise ValueError("require a pinned versioned grid-sequence NPZ with matching ordered variables")
    if (data.get("artifact_id") != ref.artifact_id or data.get("dataset_version") != ref.version
            or data.get("file_sha256") != ref.checksum.split(":")[-1].lower()
            or data.get("contract_id") != CONTRACT or data.get("parameters") != params):
        raise ValueError("source preview does not match the dataset version/checksum/window parameters")
    graph = {"graph_id": "cnn-saved-lstm-example", "name": "冻结CNN与已保存LSTM组件",
        "training_mode": "staged", "output_node": "lstm", "nodes": [
            {"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": False,
             "input_ports": ["training_data"], "output_ports": ["features"],
             "parameters": {"source_job_id": source.get("source_job_id"),
                            "expected_source_identity": source.get("source_identity")}},
            {"node_id": "lstm", "component": "LSTMBlackbox", "kind": "neural_network", "trainable": True,
             "input_ports": ["features"], "output_ports": ["predictions"],
             "parameters": {"component_definition": component_definition, "epochs": 1,
                            "batch_size": 2, "lr": .001, "seed": 31, "checkpoint_interval_batches": 1}}],
        "edges": [{"source_node": "cnn", "source_port": "features", "target_node": "lstm", "target_port": "features"}],
        "metadata": {"cnn_temporal_data": params,
                     "cnn_temporal_execution": {"extraction_batch_size": 2, "evaluation_batch_size": 2}}}
    graph = validate_cnn_temporal_graph(graph, source_job_id=source.get("source_job_id"))
    order = {"name": "冻结CNN与已保存LSTM最小联调", "recipe_snapshot": graph,
        "data_bindings": {"cnn.training_data": copy.deepcopy(ref.to_dict())}, "device": "cpu",
        "initialization_policy": "fresh", "requested_delivery_format": "onnx",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}}
    digest = hashlib.sha256(json.dumps(order, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    order["idempotency_key"] = "cnn-saved-lstm-" + digest[:32]
    return {"production-order.json": order,
        "graph-validation.json": {"graph": copy.deepcopy(graph)},
        "source-graph-validation.json": {"artifact": copy.deepcopy(ref.to_dict()), "recipe_snapshot": copy.deepcopy(graph)},
        "retry.json": {"idempotency_key": "retry-" + digest[:32]},
        "retrain.json": {"idempotency_key": "retrain-" + digest[:32]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-request", type=Path, required=True)
    parser.add_argument("--source-validation", type=Path, required=True)
    parser.add_argument("--component-definition", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    values = [json.loads(path.read_text(encoding="utf-8-sig")) for path in
              (args.validation_request, args.source_validation, args.component_definition)]
    requests = build_requests(*values)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, body in requests.items():
        with (args.output_dir / name).open("x", encoding="utf-8") as stream:
            json.dump(body, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print("Prepared 5 requests; no data read, HTTP submission or training. Revalidate the complete order before submission.")


if __name__ == "__main__":
    main()
