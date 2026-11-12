"""Explicit, measurable CNN objective contract; no latency proxy claims."""

OBJECTIVES = ("validation_standardized_mse", "trainable_parameter_count")


def multi_objective_schema():
    names = {"type": "array", "minItems": 2, "maxItems": 2, "uniqueItems": True,
             "items": {"type": "string", "enum": list(OBJECTIVES)}}
    return {"type": "object", "additionalProperties": False,
        "required": ["objectives", "selection"],
        "description": "双目标有限搜索；两目标均最小化，返回非支配候选并按显式优先级交付。",
        "properties": {
            "objectives": dict(names, description="明确包含验证标准化MSE与可训练参数量，不代表延迟或显存。"),
            "selection": {"type": "object", "additionalProperties": False,
                "required": ["strategy", "priority"], "description": "必须事先声明的交付决策。",
                "properties": {
                    "strategy": {"type": "string", "enum": ["lexicographic"],
                        "description": "按优先级依次比较目标，不混合不同单位；不是自动折中。"},
                    "priority": dict(names, description="两目标的优先顺序；首目标相同才比较次目标，再按候选顺序。")}}}}


def validate_multi_objective(spec):
    if not isinstance(spec, dict) or set(spec) != {"objectives", "selection"}:
        raise ValueError("hpo.multi_objective requires objectives and selection")
    selection = spec["selection"]
    if not isinstance(selection, dict) or set(selection) != {"strategy", "priority"}:
        raise ValueError("multi-objective selection requires strategy and priority")
    if selection["strategy"] != "lexicographic":
        raise ValueError("multi-objective selection supports explicit lexicographic priority")
    for names in (spec["objectives"], selection["priority"]):
        if not isinstance(names, list) or len(names) != 2 or any(type(n) is not str for n in names):
            raise ValueError("multi-objective names must be the two supported objectives")
        if set(names) != set(OBJECTIVES):
            raise ValueError("multi-objective names must contain both supported objectives exactly once")


def cnn_trainable_parameter_count(parameters):
    """Exact architecture count, excluding BatchNorm running-statistic buffers."""
    from dsnnml.domain.cnn_architecture import cnn_parameter_count, validate_cnn_design_parameters

    definition = validate_cnn_design_parameters(parameters)
    axes = []
    for name in ("input_variables", "output_variables"):
        values = parameters.get(name)
        if not isinstance(values, list) or not values or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("parameter-count objective requires nonempty " + name)
        axes.append(len(values))
    inputs, outputs = axes
    if definition is not None:
        return cnn_parameter_count(definition, inputs, outputs)
    channels = parameters.get("channels", [16, 32])
    kernel = parameters.get("kernel_size", 3)
    if not isinstance(channels, list) or not channels or any(type(c) is not int or c < 1 for c in channels):
        raise ValueError("parameter-count objective requires positive channels")
    if type(kernel) is not int or kernel < 1 or kernel % 2 != 1:
        raise ValueError("parameter-count objective requires a positive odd kernel")
    count, width = 0, inputs
    for out in channels:
        count += out * width * kernel * kernel + out + 2 * out
        width = out
    return count + width * outputs + outputs
