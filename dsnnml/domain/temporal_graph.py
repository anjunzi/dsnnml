"""Strict admission contract for the first explicit same-grid temporal graph."""

import math

SHAPE = "same_grid_temporal_v1"
DATA_PARAMETERS = {"field_variables", "point_ids", "sequence_length", "stride", "train_fraction", "validation_fraction"}
NETWORK_PARAMETERS = {"hidden_dims", "epochs", "batch_size", "lr", "seed", "dropout", "checkpoint_interval_batches"}


def validate_temporal_graph(graph):
    if any("component_definition" in node.parameters for node in graph.nodes):
        from dsnnml.domain.temporal_design import resolve_temporal_design

        resolve_temporal_design(graph.to_dict())
        return
    if len(graph.nodes) != 3 or graph.training_mode.value != "staged":
        raise ValueError("same-grid temporal graph requires exactly three staged nodes")
    nodes = {node.component: node for node in graph.nodes}
    expected = {"PODReducer": ("reduction", False, ("snapshots",), ("coefficients",)),
                "LSTMBlackbox": ("neural_network", True, ("coefficients",), ("predicted_coefficients",)),
                "PODDecoder": ("reconstruction", False, ("coefficients",), ("reconstructed_field",))}
    if set(nodes) != set(expected):
        raise ValueError("same-grid temporal graph requires PODReducer, LSTMBlackbox and PODDecoder")
    for component, contract in expected.items():
        node = nodes[component]
        if (node.kind.value, node.trainable, node.input_ports, node.output_ports) != contract:
            raise ValueError("invalid same-grid temporal node contract: " + component)
    edges = {(edge.source_node, edge.source_port, edge.target_node, edge.target_port) for edge in graph.edges}
    if edges != {(nodes["PODReducer"].node_id, "coefficients", nodes["LSTMBlackbox"].node_id, "coefficients"),
                 (nodes["LSTMBlackbox"].node_id, "predicted_coefficients", nodes["PODDecoder"].node_id, "coefficients")}:
        raise ValueError("same-grid temporal edges must connect POD -> LSTM -> Decoder")
    if graph.output_node != nodes["PODDecoder"].node_id:
        raise ValueError("same-grid temporal output must be PODDecoder")
    data = graph.metadata.get("temporal_data")
    if not isinstance(data, dict) or set(data) - DATA_PARAMETERS:
        raise ValueError("same-grid temporal metadata.temporal_data is required")
    for name in ("point_ids", "field_variables"):
        values = data.get(name)
        if (not isinstance(values, list) or not values or any(
            not isinstance(value, str) or not value.strip() or value != value.strip() for value in values
        ) or len(set(values)) != len(values)):
            raise ValueError(name + " must contain unique nonempty trimmed strings")
    for name, value in (("sequence_length", data.get("sequence_length")), ("stride", data.get("stride", 1))):
        _integer(name, value, 1)
    train, validation = data.get("train_fraction", 0.70), data.get("validation_fraction", 0.15)
    for name, value in (("train_fraction", train), ("validation_fraction", validation)):
        _number(name, value)
        if not 0 < value < 1:
            raise ValueError(name + " must lie in (0,1)")
    if train + validation >= 1:
        raise ValueError("temporal split fractions must leave a test set")
    pod = nodes["PODReducer"].parameters
    network = nodes["LSTMBlackbox"].parameters
    if set(pod) - {"n_modes", "energy_threshold"} or set(network) - NETWORK_PARAMETERS or nodes["PODDecoder"].parameters:
        raise ValueError("unsupported same-grid temporal node parameter")
    if pod.get("n_modes") is not None:
        _integer("n_modes", pod["n_modes"], 1)
    energy = pod.get("energy_threshold", 0.99)
    _number("energy_threshold", energy)
    if not 0 < energy <= 1:
        raise ValueError("energy_threshold must lie in (0,1]")
    for name, minimum, default in (("epochs", 1, 4), ("batch_size", 1, 8), ("seed", 0, 42)):
        _integer(name, network.get(name, default), minimum)
    _integer("checkpoint_interval_batches", network.get("checkpoint_interval_batches", 0), 0)
    if network.get("checkpoint_interval_batches", 0) and (network.get("epochs", 4) > 256 or network.get("batch_size", 8) > 1024):
        raise ValueError("temporal batch recovery budget exceeds 256 epochs or batch size 1024")
    if network.get("seed", 42) >= 2**32:
        raise ValueError("seed must be below 2**32")
    hidden = network.get("hidden_dims", [16])
    if not isinstance(hidden, list) or not hidden:
        raise ValueError("hidden_dims must be a nonempty list")
    for value in hidden:
        _integer("hidden_dims", value, 1)
    lr, dropout = network.get("lr", 0.001), network.get("dropout", 0.0)
    _number("lr", lr)
    _number("dropout", dropout)
    if lr <= 0 or not 0 <= dropout < 1:
        raise ValueError("invalid temporal learning rate or dropout")


def _integer(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(name + " must be a valid integer")


def _number(name, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be finite numeric")
