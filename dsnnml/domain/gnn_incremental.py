"""Fixed field-recipe rules; not public GNN candidate admission by themselves."""

import copy
import json
import math

from dsnnml.domain.model_graph import ComponentKind, TrainingMode


def field_candidate_nodes(graph):
    """Recognize the fixed field recipe, optionally with one frozen physics node."""
    graph.validate()
    nodes = {node.component: node for node in graph.nodes}
    expected = {"PODReducer", "GNNTopologyModel", "PODDecoder"}
    if "PINNConstraint" in nodes:
        expected.add("PINNConstraint")
    if (graph.training_mode is not TrainingMode.STAGED or len(graph.nodes) != len(expected)
            or set(nodes) != expected):
        raise ValueError("GNN candidates require the exact staged POD/GNN/decoder recipe with at most one fixed PINNConstraint")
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
    if "PINNConstraint" in nodes:
        constraint = nodes["PINNConstraint"]
        spec = constraint.parameters
        equations, weight = spec.get("equations"), spec.get("lambda_pde", .1)
        try:
            valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight > 0
        except OverflowError:
            valid_weight = False
        variables = network.parameters.get("field_variables")
        n_vars = network.parameters.get("n_vars", len(variables) if isinstance(variables, list) else 0)
        rings, sectors = network.parameters.get("n_rings", 8), network.parameters.get("n_sectors", 24)
        if (constraint.kind is not ComponentKind.PHYSICS_CONSTRAINT or constraint.trainable
                or constraint.input_ports or constraint.output_ports
                or set(spec) - {"target_node", "equations", "lambda_pde", "weight_strategy"}
                or spec.get("target_node") != network.node_id or spec.get("weight_strategy", "fixed") != "fixed"
                or not isinstance(equations, list) or not 1 <= len(equations) <= 2
                or any(not isinstance(name, str) or name not in {"mass_conservation", "momentum_conservation", "momentum_smoothness"}
                       for name in equations)
                or len({"momentum_conservation" if name == "momentum_smoothness" else name for name in equations}) != len(equations)
                or not valid_weight or type(n_vars) is not int or n_vars != 1
                or not isinstance(variables, list) or len(variables) != 1
                or any(type(size) is not int or size < 1 for size in (rings, sectors)) or rings * sectors > 2048):
            raise ValueError("GNN candidate requires one fixed positive scalar-field physics rule set")
    edges = {(edge.source_node, edge.target_node, edge.source_port, edge.target_port) for edge in graph.edges}
    if len(graph.edges) != 2 or edges != {
        (pod.node_id, network.node_id, "coefficients", "coefficients"),
        (network.node_id, decoder.node_id, "predicted_coefficients", "coefficients"),
    }:
        raise ValueError("GNN candidates require the exact field stage connections")
    return pod, network, decoder


def validate_frozen_field_recipe(parent_graph, candidate_graph):
    """Only the new budget/seed, checkpoint interval and parent reference may change.

    Includes POD settings, split rules, metadata, topology, variable order and
    every decoder setting; parent candidate lineage is replaced, not accumulated.
    """
    def frozen(graph):
        _, network, _ = field_candidate_nodes(graph)
        snapshot = graph.to_dict()
        node = next(node for node in snapshot["nodes"] if node["node_id"] == network.node_id)
        for key in ("epochs", "batch_size", "lr", "seed", "incremental", "checkpoint_interval_batches"):
            node["parameters"].pop(key, None)
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)
    if frozen(parent_graph) != frozen(candidate_graph):
        raise ValueError("GNN candidate must preserve the parent recipe except its new training budget and seed")


def field_candidate_physics(graph):
    """Resolved rules from the frozen recipe, never inferred from weights."""
    field_candidate_nodes(graph)
    node = next((node for node in graph.nodes if node.component == "PINNConstraint"), None)
    if node is None:
        return None
    return {"enabled": True, "equations": list(node.parameters["equations"]),
            "lambda_pde": float(node.parameters.get("lambda_pde", .1))}


def field_candidate_bindings(graph, artifact):
    """Bind one immutable dataset to both external ports, never split identities."""
    pod, network, _ = field_candidate_nodes(graph)
    if not isinstance(artifact, dict):
        raise ValueError("GNN candidate artifact must be an ArtifactRef object")
    return {pod.node_id + ".snapshots": copy.deepcopy(artifact), network.node_id + ".conditions": copy.deepcopy(artifact)}
