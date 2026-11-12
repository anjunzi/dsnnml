"""Controlled simulated continuous-control SAC contract."""

import math

DEFAULTS = {"episodes": 8, "horizon": 16, "batch_size": 16, "hidden": 32,
            "lr": .0003, "gamma": .99, "tau": .005, "seed": 42}


def sac_parameters(raw):
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS) - {"component_definition", "checkpoint_interval_steps"}:
        raise ValueError("unsupported SAC simulation parameter")
    p = {**DEFAULTS, **raw}
    if "checkpoint_interval_steps" in p and (type(p["checkpoint_interval_steps"]) is not int or p["checkpoint_interval_steps"] < 0):
        raise ValueError("invalid SAC checkpoint_interval_steps")
    if "component_definition" in raw:
        from dsnnml.domain.sac_architecture import validate_sac_definition

        if "hidden" in raw:
            raise ValueError("custom SAC definition and hidden are mutually exclusive")
        p["component_definition"] = validate_sac_definition(raw["component_definition"])
        p.pop("hidden")
    for name, upper in (("episodes", 256), ("horizon", 256), ("batch_size", 256), ("hidden", 256)):
        if name == "hidden" and "component_definition" in p:
            continue
        if type(p[name]) is not int or not 1 <= p[name] <= upper:
            raise ValueError(name + " exceeds controlled SAC bounds")
    if p["episodes"] * p["horizon"] > 10000 or p["batch_size"] > p["episodes"] * p["horizon"]:
        raise ValueError("SAC requires batch_size <= interaction budget <= 10000")
    if type(p["seed"]) is not int or not 0 <= p["seed"] < 2**32:
        raise ValueError("invalid SAC seed")
    for name in ("lr", "gamma", "tau"):
        value = p[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError("invalid SAC " + name)
    return p
