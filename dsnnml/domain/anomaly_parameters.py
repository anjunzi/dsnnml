"""Pure Transformer training parameter resolution shared by execution and admission."""

from __future__ import annotations

import math
import typing as _typing
from typing import Any

_DEFAULTS = {
    "d_model": 32,
    "n_heads": 4,
    "n_layers": 2,
    "ffn_dim": 64,
    "dropout": 0.1,
    "epochs": 20,
    "batch_size": 16,
    "lr": 0.001,
    "threshold_quantile": 0.99,
    "seed": 42,
}


def anomaly_structure_defaults():
    """Owned pure subset of the executor defaults, without importing a model."""
    return {key: _DEFAULTS[key] for key in ("d_model", "n_heads", "n_layers", "ffn_dim", "dropout")}


def resolve_anomaly_parameters(raw: _typing.Dict[str, Any]) -> _typing.Dict[str, Any]:
    supplied = dict(raw)
    if "component_definition" in supplied:
        from dsnnml.domain.transformer_architecture import transformer_definition_for_parameters

        definition = transformer_definition_for_parameters(supplied)
        supplied["component_definition"] = definition
        supplied.update({k: definition["architecture"][k] for k in _DEFAULTS if k in definition["architecture"]})
    unknown = set(supplied) - set(_DEFAULTS) - {
        "sensor_variables", "seq_len", "incremental", "component_definition", "checkpoint_interval_batches",
    }
    if unknown:
        raise ValueError("unknown anomaly parameters: " + ", ".join(sorted(unknown)))
    parameters = {**_DEFAULTS, **supplied}
    interval = parameters.get("checkpoint_interval_batches", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
    sensors = parameters.get("sensor_variables")
    if (
        not isinstance(sensors, list)
        or not sensors
        or not all(isinstance(name, str) and name.strip() for name in sensors)
    ):
        raise ValueError("sensor_variables must be a non-empty list of names")
    sensors = [name.strip() for name in sensors]
    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor_variables must not contain duplicates")
    parameters["sensor_variables"] = sensors
    for name in (
        "seq_len",
        "d_model",
        "n_heads",
        "n_layers",
        "ffn_dim",
        "epochs",
        "batch_size",
        "seed",
    ):
        value = parameters.get(name)
        minimum = 2 if name == "seq_len" else 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] > 2**64 - 1:
        raise ValueError("seed must be <= 2**64-1")
    if parameters["d_model"] % parameters["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    for name in ("dropout", "lr", "threshold_quantile"):
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        parameters[name] = value
    if not 0 <= parameters["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    if parameters["lr"] <= 0:
        raise ValueError("lr must be greater than zero")
    if not 0 < parameters["threshold_quantile"] < 1:
        raise ValueError("threshold_quantile must be in (0, 1)")
    if "incremental" in parameters:
        from dsnnml.domain.incremental import validate_incremental

        validate_incremental(parameters["incremental"], parameters, "TransformerAnomalyDetector")
        if (parameters["epochs"] > 256 or parameters["batch_size"] > 1024
                or parameters["lr"] > 1 or parameters["seed"] >= 2**32):
            raise ValueError("anomaly candidate epochs/batch_size/lr/seed exceed the candidate contract")
    return parameters
