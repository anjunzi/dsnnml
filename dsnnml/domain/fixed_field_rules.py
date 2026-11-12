"""Pure existing fixed-positive scalar annulus rule validation."""

import math

CONTRACT = "annulus-scalar-distortion-regularization-v1"
NAMES = {"mass_conservation": "mass_conservation", "momentum_conservation": "momentum_conservation",
         "momentum_smoothness": "momentum_conservation"}


def fixed_field_rule_names(physics, *, n_rings, n_sectors, n_vars):
    if (not isinstance(physics, dict) or not {"enabled", "equations", "lambda_pde"} <= set(physics)
            or set(physics) - {"enabled", "equations", "lambda_pde", "weight_strategy"}
            or physics["enabled"] is not True or physics.get("weight_strategy", "fixed") != "fixed"):
        raise ValueError("fixed field physics requires enabled fixed-weight rules")
    equations, weight = physics["equations"], physics["lambda_pde"]
    if (not isinstance(equations, list) or not equations or len(equations) > 2
            or any(not isinstance(name, str) or name not in NAMES for name in equations)
            or len({NAMES[name] for name in equations}) != len(equations)):
        raise ValueError("unsupported or duplicate fixed field equations")
    try:
        valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight > 0
    except OverflowError:
        valid_weight = False
    if not valid_weight:
        raise ValueError("fixed field physics requires a finite positive weight")
    if (any(type(value) is not int or value < 1 for value in (n_rings, n_sectors, n_vars))
            or n_vars != 1 or n_rings * n_sectors > 2048):
        raise ValueError("fixed field physics requires a bounded scalar annulus topology")
    return [NAMES[name] for name in equations]
