"""Shared validation for one concrete CNN grid-training configuration."""

import math


def normalize_cnn_parameters(raw):
    from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
    from dsnnml.domain.cnn_geometry import AXIS_FIELDS, spatial_dimension, spatial_shape

    defaults = {
        "channels": [16, 32], "kernel_size": 3, "epochs": 20,
        "batch_size": 16, "lr": 0.001, "seed": 42,
    }
    required = {"input_variables", "output_variables", *AXIS_FIELDS[spatial_dimension(raw)]}
    unknown = set(raw) - set(defaults) - required - {"checkpoint_interval_batches", "incremental", "component_definition"}
    if unknown:
        raise ValueError(f"unknown CNN parameters: {sorted(unknown)}")
    if required - set(raw):
        raise ValueError(f"CNN requires parameters: {sorted(required - set(raw))}")
    definition = validate_cnn_design_parameters(raw)
    spatial_shape(raw)
    if definition is not None:
        defaults.pop("channels")
        defaults.pop("kernel_size")
    parameters = {**defaults, **raw}
    if definition is not None:
        parameters["component_definition"] = definition
    if "incremental" in parameters:
        from dsnnml.domain.incremental import validate_incremental

        validate_incremental(parameters["incremental"], parameters)
    interval = parameters.get("checkpoint_interval_batches", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
    if interval == 0:
        parameters.pop("checkpoint_interval_batches", None)
    for name in ("input_variables", "output_variables"):
        value = parameters[name]
        if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(f"{name} must be a non-empty list of variable names")
        names = [item.strip() for item in value]
        if len(set(names)) != len(names):
            raise ValueError(f"{name} must contain unique variable names")
        parameters[name] = names
    for name in (*AXIS_FIELDS[spatial_dimension(parameters)], "epochs", "batch_size", "seed") + (() if definition else ("kernel_size",)):
        value = parameters[name]
        minimum = 0 if name == "seed" else (2 if name.startswith("grid_") else 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if definition is None:
        if parameters["kernel_size"] % 2 != 1:
            raise ValueError("kernel_size must be odd to preserve grid dimensions")
        channels = parameters["channels"]
        if not isinstance(channels, list) or not channels or any(
            isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in channels
        ):
            raise ValueError("channels must be a non-empty list of positive integers")
        parameters["channels"] = list(channels)
    lr = parameters["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number")
    parameters["lr"] = float(lr)
    return parameters
