"""Frozen standalone or physics-constrained LSTM candidate recipe contract.

Recognition does not grant public admission, device or snapshot eligibility.
"""

import json
import math

from dsnnml.domain.model_graph import ComponentKind, TrainingMode


def lstm_candidate_node(graph):
    """Locate the single network without depending on serialized node order."""
    graph.validate()
    nodes = {node.component: node for node in graph.nodes}
    expected = {"LSTMBlackbox"}
    if "PINNConstraint" in nodes:
        expected.add("PINNConstraint")
    if (len(graph.nodes) != len(expected) or set(nodes) != expected
            or graph.training_mode is not TrainingMode.STAGED or graph.edges):
        raise ValueError("LSTM candidate requires one staged network and at most one fixed physics node")
    network = nodes["LSTMBlackbox"]
    if (network.kind is not ComponentKind.NEURAL_NETWORK or not network.trainable
            or network.input_ports != ("training_data",)
            or network.output_ports != ("predictions",)
            or graph.output_node != network.node_id
            or any("hpo" in node.parameters for node in graph.nodes)):
        raise ValueError("unsupported LSTM candidate training roles, ports or HPO")
    if "component_definition" in network.parameters:
        from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters

        lstm_definition_for_parameters(network.parameters)
    if "PINNConstraint" in nodes:
        physics = nodes["PINNConstraint"]
        spec = physics.parameters
        equations, weight = spec.get("equations"), spec.get("lambda_pde", .1)
        try:
            valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight > 0
        except OverflowError:
            valid_weight = False
        if (physics.kind is not ComponentKind.PHYSICS_CONSTRAINT or physics.trainable
                or physics.input_ports or physics.output_ports
                or set(spec) - {"target_node", "equations", "lambda_pde", "weight_strategy"}
                or spec.get("target_node") != network.node_id
                or spec.get("weight_strategy", "fixed") != "fixed"
                or not isinstance(equations, list) or not equations
                or any(not isinstance(item, str) or not item.strip() or item != item.strip()
                       for item in equations)
                or len(set(equations)) != len(equations) or not valid_weight):
            raise ValueError("LSTM physics candidate requires a fixed rule graph and positive weight")
        required = {
            "temperature_bound": ({"T3"}, {"T4"}),
            "thrust_monotonicity": ({"Wf"}, {"F"}),
            "sfc_consistency": ({"Wf"}, {"F", "SFC"}),
            "energy_conservation": ({"T3"}, {"T4"}),
            "mass_conservation": ({"Wf"}, set()),
        }
        inputs = network.parameters.get("input_variables", [])
        outputs = network.parameters.get("output_variables", [])
        if any(not isinstance(names, list) or not names
               or any(not isinstance(name, str) or not name for name in names)
               or len(set(names)) != len(names) for names in (inputs, outputs)):
            raise ValueError("LSTM physics requires explicit unique variable names")
        if (not set(equations) <= set(required) or set(equations) == {"mass_conservation"}
                or any(not required[name][0] <= set(inputs) or not required[name][1] <= set(outputs)
                       for name in equations)
                or "energy_conservation" in equations and "W_air" in inputs and "Wf" not in inputs):
            raise ValueError("LSTM physics rules must resolve and include a prediction-dependent rule")
    return network


def validate_frozen_lstm_recipe(parent_graph, candidate_graph):
    """Only budget, seed and parent identity change; node ordering is irrelevant."""
    def frozen(graph):
        network = lstm_candidate_node(graph)
        snapshot = graph.to_dict()
        for node in snapshot["nodes"]:
            if node["node_id"] == network.node_id:
                for key in ("epochs", "batch_size", "lr", "seed", "incremental"):
                    node["parameters"].pop(key, None)
        snapshot["nodes"].sort(key=lambda node: node["node_id"])
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)

    if frozen(parent_graph) != frozen(candidate_graph):
        raise ValueError("LSTM candidate must preserve the parent recipe except budget, seed and lineage")
