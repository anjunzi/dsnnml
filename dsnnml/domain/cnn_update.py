"""Pure, target-architecture-relative update selection for CNN candidates."""

import re


def validate_cnn_update_policy(policy, parameters=None):
    required = {"mode", "batch_norm_statistics"}
    if not isinstance(policy, dict) or not required <= set(policy) or set(policy) - required - {"modules"}:
        raise ValueError("CNN update policy requires mode and batch_norm_statistics; optional modules only")
    if policy["mode"] not in ("all", "head_only", "selected_modules"):
        raise ValueError("invalid CNN update mode")
    if policy["batch_norm_statistics"] not in ("freeze", "update_selected"):
        raise ValueError("invalid CNN batch_norm_statistics")
    modules = policy.get("modules", [])
    if not isinstance(modules, list) or any(
        not isinstance(name, str) or not re.fullmatch(r"head|blocks\.(0|[1-9][0-9]*)", name) for name in modules
    ) or len(set(modules)) != len(modules):
        raise ValueError("CNN modules must be unique head or blocks.N identifiers")
    if (policy["mode"] == "selected_modules") != bool(modules):
        raise ValueError("CNN modules must be nonempty only for selected_modules")
    if parameters is not None:
        available = cnn_update_modules(parameters)
        if set(modules) - set(available):
            raise ValueError("CNN selected module does not exist in the target architecture")
    return {"mode": policy["mode"], "modules": list(modules), "batch_norm_statistics": policy["batch_norm_statistics"]}


def cnn_update_modules(parameters):
    """Map stable semantic module IDs to actual PyTorch paths without importing Torch."""
    definition = parameters.get("component_definition")
    if definition is not None:
        from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters

        definition = validate_cnn_design_parameters(parameters)
        blocks = definition["architecture"]["blocks"]
    else:
        channels = parameters.get("channels", [16, 32])
        if not isinstance(channels, list) or not channels or any(type(width) is not int or width < 1 for width in channels):
            raise ValueError("invalid CNN channels")
        blocks = [{"batch_norm": True} for _ in channels]
    result, offset = {}, 0
    for index, block in enumerate(blocks):
        size = 3 if block["batch_norm"] else 2
        result["blocks." + str(index)] = ["conv." + str(offset + i) for i in range(size)]
        offset += size
    result["head"] = ["head"]
    return result
