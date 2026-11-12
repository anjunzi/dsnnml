"""Explicit whole-module inheritance, never shape-only automatic matching."""

import copy
import re

from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
from dsnnml.domain.cnn_geometry import kernel_shape, spatial_dimension
from dsnnml.domain.cnn_update import cnn_update_modules, validate_cnn_update_policy

CONTRACT = "cnn-module-transfer-v1"


def cnn_architecture(parameters):
    definition = validate_cnn_design_parameters(parameters)
    if definition is not None:
        return copy.deepcopy(definition["architecture"])
    cnn_update_modules(parameters)  # Validates the built-in channel list.
    kernel = parameters.get("kernel_size", 3)
    if type(kernel) is not int or kernel < 1 or kernel % 2 != 1:
        raise ValueError("invalid parent CNN kernel")
    return {"contract": "cnn-sequential-v1", "blocks": [
        {"out_channels": width, "kernel_size": kernel, "batch_norm": True, "activation": "relu"}
        for width in parameters.get("channels", [16, 32])], "global_pool": "avg",
        "head": {"hidden_dims": [], "activation": "relu", "dropout": 0.0}}


def module_signatures(parameters):
    architecture = cnn_architecture(parameters)
    signatures, width = {}, len(parameters["input_variables"])
    for index, block in enumerate(architecture["blocks"]):
        signatures["blocks." + str(index)] = {"kind": "conv_block", "in_channels": width, **block}
        signatures["blocks." + str(index)]["spatial_dimension"] = spatial_dimension(parameters)
        signatures["blocks." + str(index)]["kernel_size"] = (
            kernel_shape(block["kernel_size"], spatial_dimension(parameters)) if "component_definition" in parameters
            else (block["kernel_size"],) * spatial_dimension(parameters))
        width = block["out_channels"]
    head = architecture["head"]
    signatures["head"] = {"kind": "head", "input_width": width, "output_width": len(parameters["output_variables"]),
                          "global_pool": architecture["global_pool"], **head}
    if not head["hidden_dims"]:
        signatures["head"]["activation"] = None  # No hidden activation is executed.
    return signatures


def validate_cnn_transfer(spec, parameters=None, source_parameters=None):
    if not isinstance(spec, dict) or set(spec) != {"contract", "module_mapping", "initialization"}:
        raise ValueError("CNN transfer requires contract, module_mapping and initialization only")
    if spec["contract"] != CONTRACT or spec["initialization"] != "pytorch_default_seeded":
        raise ValueError("unsupported CNN transfer contract or initialization")
    mapping = spec["module_mapping"]
    if not isinstance(mapping, list) or not 1 <= len(mapping) <= 9:
        raise ValueError("CNN transfer requires 1..9 explicit module mappings")
    sources, targets = set(), set()
    for item in mapping:
        if not isinstance(item, dict) or set(item) != {"source", "target"} or any(
            not isinstance(item[key], str) or not re.fullmatch(r"head|blocks\.(0|[1-9][0-9]*)", item[key])
            for key in ("source", "target")
        ):
            raise ValueError("CNN transfer module IDs must be head or blocks.N")
        if item["source"] in sources or item["target"] in targets:
            raise ValueError("CNN transfer must be one-to-one, without duplicate sources or targets")
        sources.add(item["source"])
        targets.add(item["target"])
    if parameters is not None:
        if validate_cnn_design_parameters(parameters) is None:
            raise ValueError("CNN transfer target must be a sealed custom component definition")
        signatures = module_signatures(parameters)
        if targets - set(signatures):
            raise ValueError("CNN transfer target module does not exist")
        policy = validate_cnn_update_policy(parameters.get("incremental", {}).get("update_policy"), parameters)
        selected = (set(signatures) if policy["mode"] == "all" else
                    {"head"} if policy["mode"] == "head_only" else set(policy["modules"]))
        new = set(signatures) - targets
        if new - selected:
            raise ValueError("newly initialized CNN modules must be selected for training")
        if policy["batch_norm_statistics"] == "freeze" and any(signatures[name].get("batch_norm") for name in new):
            raise ValueError("new CNN BatchNorm statistics must use update_selected")
        if source_parameters is not None:
            if spatial_dimension(source_parameters) != spatial_dimension(parameters):
                raise ValueError("CNN transfer cannot cross spatial dimensions")
            parent = module_signatures(source_parameters)
            previous = source_parameters.get("component_definition")
            target_definition = parameters["component_definition"]
            if previous is not None and all(previous[name] == target_definition[name] for name in ("component_id", "component_version")):
                raise ValueError("CNN transfer target must have a new component ID or version")
            for field in ("input_variables", "output_variables", "grid_length", "grid_depth", "grid_height", "grid_width"):
                if source_parameters.get(field) != parameters.get(field):
                    raise ValueError("CNN transfer must preserve physical axes and grid: " + field)
            for item in mapping:
                if item["source"] not in parent or parent[item["source"]] != signatures[item["target"]]:
                    raise ValueError("CNN transfer local module structure mismatch: " + item["source"] + " -> " + item["target"])
    return copy.deepcopy(spec)
