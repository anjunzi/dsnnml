"""Source-derived feature interface, not permission to execute a composition."""

import math

from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
from dsnnml.domain.cnn_geometry import AXIS_FIELDS, layout, spatial_dimension, spatial_shape
from dsnnml.domain.cnn_transfer import cnn_architecture

CONTRACT = "cnn-pooled-features-v1"


def cnn_feature_contract(parameters):
    """Validate structure-only input without Torch, files or training state."""
    if not isinstance(parameters, dict):
        raise ValueError("CNN feature parameters must be an object")
    required = {"input_variables", "output_variables", *AXIS_FIELDS[spatial_dimension(parameters)]}
    allowed = required | {"channels", "kernel_size", "component_definition"}
    if not isinstance(parameters, dict) or required - set(parameters) or set(parameters) - allowed:
        raise ValueError("CNN feature parameters require physical axes/grid and only structure fields")
    axes = {}
    for name in ("input_variables", "output_variables"):
        values = parameters[name]
        if (not isinstance(values, list) or not values
                or not all(isinstance(v, str) and v.strip() for v in values)):
            raise ValueError(name + " must contain nonempty variable names")
        values = [v.strip() for v in values]
        if len(set(values)) != len(values):
            raise ValueError(name + " must contain unique variable names")
        axes[name] = values
    shape = spatial_shape(parameters)
    definition = validate_cnn_design_parameters(parameters)
    if definition is None:
        channels = parameters.get("channels", [16, 32])
        if (not isinstance(channels, list) or not channels
                or not all(type(v) is int and v > 0 for v in channels)):
            raise ValueError("channels must contain positive integer widths")
    architecture = cnn_architecture(parameters)
    channels = len(axes["input_variables"])
    return {
        "contract": CONTRACT,
        "validation_scope": "structure_only",
        "extraction_point": "pool(conv(normalized_grids)).flatten(1)",
        "input_shape": [None, channels, *shape],
        "flat_input_shape": [None, channels * math.prod(shape)],
        "output_shape": [None, architecture["blocks"][-1]["out_channels"]],
        "input_layout": layout(len(shape)),
        "input_variables": axes["input_variables"],
        "regression_output_variables": axes["output_variables"],
        "global_pool": architecture["global_pool"],
        "component_identity": ({key: definition[key] for key in
            ("component_id", "component_version", "definition_sha256")} if definition else None),
        "normalization": "pinned_source_input_mean_and_scale",
        "output_semantics": "latent_features_without_physical_units",
        "regression_head_included": False,
        "output_denormalization": False,
        "weights_verified": False,
        "production_port_available": False,
        "composition_training_supported": False,
        "description_zh": "回归头之前的全局池化特征；不是预测值、POD系数、空间节点或时序窗口。这里只校验结构，不加载权重或授予组合生产资格。",
    }
