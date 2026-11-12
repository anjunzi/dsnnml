"""Pure CNN spatial-axis rules shared by data, training and feature adapters."""

import math

AXIS_FIELDS = {1: ("grid_length",), 2: ("grid_height", "grid_width"),
               3: ("grid_depth", "grid_height", "grid_width")}
ALL_AXES = {name for fields in AXIS_FIELDS.values() for name in fields}


def spatial_constraints(*, nested_definition=False):
    """JSON Schema axis requirements; omitted dimension means the existing 2D."""
    def selected(dimension):
        condition = {"required": ["spatial_dimension"], "properties": {"spatial_dimension": {"const": dimension}}}
        if nested_definition:
            condition = {"required": ["component_definition"], "properties": {"component_definition": {
                "required": ["architecture"], "properties": {"architecture": condition}}}}
        return condition
    def axes(dimension):
        return {"required": list(AXIS_FIELDS[dimension]),
                "not": {"anyOf": [{"required": [name]} for name in sorted(ALL_AXES - set(AXIS_FIELDS[dimension]))]}}
    return [{"if": selected(1), "then": axes(1), "else": {
        "if": selected(3), "then": axes(3), "else": axes(2)}}]


def spatial_dimension(parameters):
    definition = parameters.get("component_definition")
    if definition is not None:
        if not isinstance(definition, dict) or not isinstance(definition.get("architecture"), dict):
            raise ValueError("invalid CNN component architecture")
        dimension = definition["architecture"].get("spatial_dimension", 2)
    else:
        dimension = parameters.get("spatial_dimension", 2)
    if type(dimension) is not int or dimension not in AXIS_FIELDS:
        raise ValueError("CNN spatial_dimension must be 1, 2 or 3")
    return dimension


def spatial_shape(parameters):
    dimension = spatial_dimension(parameters)
    fields = AXIS_FIELDS[dimension]
    if (ALL_AXES - set(fields)) & set(parameters):
        raise ValueError("CNN contains grid axes incompatible with spatial_dimension")
    shape = tuple(parameters.get(name) for name in fields)
    if any(type(size) is not int or size < 2 for size in shape):
        raise ValueError("CNN requires integer grid axes >=2: " + ", ".join(fields))
    return shape


def layout(dimension):
    return {1: "NCL_C_order", 2: "NCHW_C_order", 3: "NCDHW_C_order"}[dimension]


def kernel_shape(kernel, dimension):
    values = [kernel] * dimension if type(kernel) is int else kernel
    if (not isinstance(values, list) or len(values) != dimension
            or any(type(v) is not int or v not in (1, 3, 5, 7) for v in values)):
        raise ValueError("CNN kernel_size must be 1, 3, 5 or 7, or one such value per spatial axis")
    return tuple(values)


def check_activation_budget(parameters, shape):
    """Conservative ND activation estimate, not an allocator/RSS guarantee."""
    dimension = spatial_dimension(parameters)
    if dimension == 2:
        return  # Preserve the existing 2D execution contract.
    blocks = parameters["component_definition"]["architecture"]["blocks"]
    channels = len(parameters["input_variables"]) + sum(b["out_channels"] for b in blocks)
    estimate = parameters["batch_size"] * math.prod(shape) * channels * 4 * 8
    if estimate > 64 * 1024 * 1024:
        raise ValueError("CNN ND estimated activation budget exceeds 64 MiB; reduce batch/grid/architecture")
