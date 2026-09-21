"""Fixed field-recipe rules; not public GNN candidate admission by themselves."""

import copy
import json

from dsnnml.domain.model_graph import ComponentKind, TrainingMode


def field_candidate_nodes(graph):
    """Require exactly the existing no-physics POD -> GNN -> decoder recipe."""
    graph.validate()
    nodes = {node.component: node for node in graph.nodes}
    if (graph.training_mode is not TrainingMode.STAGED or len(graph.nodes) != 3
            or set(nodes) != {"PODReducer", "GNNTopologyModel", "PODDecoder"}):
        raise ValueError("GNN candidates require exactly staged PODReducer -> GNNTopologyModel -> PODDecoder without PINN")
    pod, network, decoder = (nodes[key] for key in ("PODReducer", "GNNTopologyModel", "PODDecoder"))
    if (pod.kind is not ComponentKind.REDUCTION or pod.trainable
            or network.kind is not ComponentKind.NEURAL_NETWORK or not network.trainable
            or decoder.kind is not ComponentKind.RECONSTRUCTION or decoder.trainable
            or pod.input_ports != ("snapshots",) or pod.output_ports != ("coefficients",)
            or len(network.input_ports) != 2 or set(network.input_ports) != {"coefficients", "conditions"}
            or network.output_ports != ("predicted_coefficients",)
            or decoder.input_ports != ("coefficients",) or decoder.output_ports != ("reconstructed_field",)
            or graph.output_node != decoder.node_id
            or any("hpo" in node.parameters for node in graph.nodes)
            or "incremental" in pod.parameters or "incremental" in decoder.parameters):
        raise ValueError("GNN candidate node kinds, ports or training roles are unsupported")
    edges = {(edge.source_node, edge.target_node, edge.source_port, edge.target_port) for edge in graph.edges}
    if len(graph.edges) != 2 or edges != {
        (pod.node_id, network.node_id, "coefficients", "coefficients"),
        (network.node_id, decoder.node_id, "predicted_coefficients", "coefficients"),
    }:
        raise ValueError("GNN candidates require the exact field stage connections")
    return pod, network, decoder


def validate_frozen_field_recipe(parent_graph, candidate_graph):
    """Only the new budget/seed and pinned parent reference may change.

    Includes POD settings, split rules, metadata, topology, variable order and
    every decoder setting; parent candidate lineage is replaced, not accumulated.
    """
    def frozen(graph):
        _, network, _ = field_candidate_nodes(graph)
        snapshot = graph.to_dict()
        node = next(node for node in snapshot["nodes"] if node["node_id"] == network.node_id)
        for key in ("epochs", "batch_size", "lr", "seed", "incremental"):
            node["parameters"].pop(key, None)
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)
    if frozen(parent_graph) != frozen(candidate_graph):
        raise ValueError("GNN candidate must preserve the parent recipe except its new training budget and seed")


def field_candidate_bindings(graph, artifact):
    """Bind one immutable dataset to both external ports, never split identities."""
    pod, network, _ = field_candidate_nodes(graph)
    if not isinstance(artifact, dict):
        raise ValueError("GNN candidate artifact must be an ArtifactRef object")
    return {pod.node_id + ".snapshots": copy.deepcopy(artifact), network.node_id + ".conditions": copy.deepcopy(artifact)}
