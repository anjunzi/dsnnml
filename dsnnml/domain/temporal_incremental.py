"""Frozen same-grid candidate recipe rules; not public admission by themselves."""

import copy
import json

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.incremental import validate_incremental
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.temporal_graph import validate_temporal_graph


def temporal_candidate_nodes(graph):
    graph.validate()
    snapshot = copy.deepcopy(graph.to_dict())
    for node in snapshot["nodes"]:
        if node["component"] == "LSTMBlackbox":
            node["parameters"].pop("incremental", None)
    validate_temporal_graph(ModelGraph.from_dict(snapshot))
    nodes = {node.component: node for node in graph.nodes}
    return tuple(nodes[name] for name in ("PODReducer", "LSTMBlackbox", "PODDecoder"))


def validate_frozen_temporal_recipe(parent, candidate):
    def frozen(graph):
        _, network, _ = temporal_candidate_nodes(graph)
        snapshot = copy.deepcopy(graph.to_dict())
        node = next(node for node in snapshot["nodes"] if node["node_id"] == network.node_id)
        for key in ("epochs", "batch_size", "lr", "seed", "incremental", "checkpoint_interval_batches"):
            node["parameters"].pop(key, None)
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)

    if frozen(parent) != frozen(candidate):
        raise ValueError("temporal candidate must freeze the complete parent recipe except new budget and seed")


def validate_temporal_candidate_artifact(value, parameters):
    ref = ArtifactRef.from_value(value)
    if (ref.kind != "dataset" or ref.format not in {"npz", "application/x-npz"}
            or not ref.checksum.startswith("sha256:") or ref.metadata.get("contract_id") != "same-grid-temporal-v1"):
        raise ValueError("temporal candidate requires a pinned same-grid-temporal-v1 NPZ")
    version = ref.metadata.get("dataset_version")
    if not isinstance(version, str) or not version.strip() or version != version.strip():
        raise ValueError("temporal candidate requires trimmed metadata.dataset_version")
    for axis in ("field_variables", "point_ids"):
        values = ref.metadata.get(axis)
        if (not isinstance(values, list) or not values or values != parameters.get(axis)
                or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError("temporal candidate ordered axis mismatch: " + axis)
    return ref


def validate_temporal_assessment(assessment, parameters):
    """The same two fixed NPZ roles for staged and Joint field candidates."""
    if not isinstance(assessment, dict) or set(assessment) != {"retention_data", "adaptation_data"}:
        raise ValueError("temporal candidate assessment requires both fixed dataset roles")
    for value in assessment.values():
        validate_temporal_candidate_artifact(value, parameters)


def resolved_temporal_candidate_parameters(graph):
    _, network, _ = temporal_candidate_nodes(graph)
    params = network.parameters
    budget = {key: params.get(key, default) for key, default in (("epochs", 4), ("batch_size", 8), ("lr", .001), ("seed", 42))}
    if "checkpoint_interval_batches" in params:
        budget["checkpoint_interval_batches"] = params["checkpoint_interval_batches"]
    if budget["epochs"] > 256 or budget["batch_size"] > 1024 or budget["lr"] > 1:
        raise ValueError("temporal candidate training budget exceeded")
    spec = params.get("incremental")
    # The shared identity validator's LSTM assessment branch is for blackbox
    # Parquet/h-c models. Same-grid assessment uses its own NPZ/axis contract.
    validate_incremental({k: v for k, v in spec.items() if k != "assessment"} if isinstance(spec, dict) else spec,
                         component="LSTMBlackbox")
    if "assessment" in spec:
        validate_temporal_assessment(spec["assessment"], graph.metadata["temporal_data"])
    return budget, copy.deepcopy(spec)
