"""Canonical modal parameters shared by admission and node execution."""

import math

DEFAULTS = dict(hidden=64, epochs=20, batch_size=16, seed=0, lr=.001, lr_scheduler="cosine",
                early_stopping_patience=15, early_stopping_min_delta=1e-5, grad_clip=1.)


def modal_dimensions_valid(n_low, rank, features):
    """Shared fixed-POD dimensional contract, without importing tensor libraries."""
    return (all(type(v) is int for v in (n_low, rank, features))
            and 1 <= features <= 4096 and 1 <= n_low < rank <= min(features, 512))


def validate_modal_parameters(supplied):
    if not isinstance(supplied, dict) or "n_low" not in supplied or set(supplied) - set(DEFAULTS) - {"n_low"}:
        raise ValueError("modal parameters require n_low and only supported settings")
    result = dict(DEFAULTS, **supplied)
    for name in ("n_low", "hidden", "epochs", "batch_size", "early_stopping_patience"):
        value = result[name]
        if type(value) is not int or value < 1:
            raise ValueError(name + " must be a positive integer")
    if result["n_low"] >= 512 or result["hidden"] > 1024:
        raise ValueError("modal rank or hidden width exceeds supported dimensions")
    if type(result["seed"]) is not int or not 0 <= result["seed"] < 2**32:
        raise ValueError("modal seed must be an integer in [0, 2**32)")
    if result["lr_scheduler"] not in ("none", "cosine"):
        raise ValueError("modal scheduler must be none or cosine")
    for name in ("lr", "early_stopping_min_delta", "grad_clip"):
        value = result[name]
        if name == "grad_clip" and value is None:
            continue
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (name != "early_stopping_min_delta" and value == 0)):
            raise ValueError("invalid modal numeric parameter: " + name)
    return result
