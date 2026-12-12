"""Read-only same-grid parent inference state; no candidate API admission."""

from dsnnml.domain.temporal_graph import SHAPE
from dsnnml.domain.temporal_incremental import temporal_candidate_nodes
from dsnnml.service.parent_snapshot import _temporal_snapshot_location, read_pinned_snapshot
from dsnnml.service.temporal_snapshot import validate_temporal_snapshot


def read_temporal_parent(parent, spec, graph, *, check=lambda: None, read_guard=None):
    """Bind an owned successful Run's stage to its frozen recipe and CPU model.

    The caller supplies the authenticated parent recipe and service-owned Run
    directory, not client-provided paths. New data semantics and candidate
    eligibility remain separate checks; this function never starts training.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    observed = set()

    def path_guard(path):
        guard(path)
        observed.add(path)

    _, node, _ = temporal_candidate_nodes(graph)
    check()
    location = _temporal_snapshot_location(parent, spec, read_guard=path_guard)
    manifest = location[2]
    if manifest["node_id"] != node.node_id:
        raise ValueError("temporal parent stage does not match frozen recipe node")
    payload = read_pinned_snapshot(parent, {k: v for k, v in spec.items() if k != "assessment"},
                                  "LSTMBlackbox", execution_shape=SHAPE, read_guard=path_guard)
    check()
    if _temporal_snapshot_location(parent, spec, read_guard=path_guard) != location:
        raise ValueError("temporal parent stage changed during read")
    fit = validate_temporal_snapshot(payload, node_id=node.node_id,
                                     execution_fingerprint=manifest["execution_fingerprint"], check=check)
    data = graph.metadata["temporal_data"]
    from dsnnml.domain.temporal_design import (
        model_temporal_definitions,
        resolve_temporal_design,
        temporal_graph_definitions,
    )

    definitions = temporal_graph_definitions(graph)
    if model_temporal_definitions(fit.model) != definitions:
        raise ValueError("temporal parent definitions differ from frozen recipe")
    resolved_graph = graph
    if definitions:
        raw = graph.to_dict()
        for item in raw["nodes"]:
            item["parameters"].pop("incremental", None)
        resolved_graph, _ = resolve_temporal_design(raw)
    params = next(item.parameters for item in resolved_graph.nodes if item.component == "LSTMBlackbox")
    plan = payload["training_evidence"]["window_plans"]["train"]
    state = manifest["outputs"]["stage_state"]
    if (list(fit.point_ids) != data["point_ids"] or list(fit.field_variables) != data["field_variables"]
            or fit.model.sequence_length != data["sequence_length"] or plan["stride"] != data.get("stride", 1)
            or list(fit.model.network.config.hidden_dims) != params.get("hidden_dims", [16])
            or fit.model.network.config.dropout != params.get("dropout", 0.0)
            or fit.source_identity != state.get("source_identity") or fit.basis_identity != state.get("basis_identity")):
        raise ValueError("temporal parent numerical state disagrees with frozen recipe or stage")
    plans = payload["training_evidence"]["window_plans"]
    count = plans["test"]["stop"]
    train_stop = int(count * data.get("train_fraction", 0.70))
    validation_stop = train_stop + int(count * data.get("validation_fraction", 0.15))
    pod = next(node for node in resolved_graph.nodes if node.component == "PODReducer")
    if (plans["train"]["stop"] != train_stop or plans["validation"]["stop"] != validation_stop
            or (pod.parameters.get("n_modes") is not None and fit.model.pod.config.n_modes != pod.parameters["n_modes"])
            or len(fit.history) != params.get("epochs", 4)):
        raise ValueError("temporal parent split, rank or completed budget disagrees with recipe")
    for path in observed:
        guard(path)
    return fit, payload["training_evidence"]
