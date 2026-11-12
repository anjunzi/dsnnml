"""Static DMD/RBF call explanations using authoritative algorithm planning rules."""

from dsnnml.domain.algorithm_definition import (
    CONTRACTS,
    rbf_dimension_plan,
    snapshot_dimension_plan,
    validate_algorithm_configuration,
    validate_algorithm_definition,
)
from dsnnml.domain.shape_operations import MAX_DIMENSION, FunctionalShapes, ShapeError, dimension


def _configuration(component, parameters, defaults):
    if set(parameters) - set(defaults) - {"component_definition"}:
        key = sorted(set(parameters) - set(defaults) - {"component_definition"})[0]
        raise ShapeError("只接受算法结构配置，不传文件、设备、拟合数据或制品。", "parameters." + key)
    definition = None
    if "component_definition" in parameters:
        if set(defaults) & set(parameters):
            raise ShapeError("派生定义与同名配置字段互斥。", "parameters.component_definition")
        try:
            definition = validate_algorithm_definition(parameters["component_definition"])
            if definition["base_component"] != component:
                raise ValueError("base_component differs from requested component")
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ShapeError("算法定义不符合现有合同：" + str(exc), "parameters.component_definition") from exc
        return definition["configuration"], definition
    try:
        config = validate_algorithm_configuration(component, dict(defaults, **parameters, contract=CONTRACTS[component]))
    except ValueError as exc:
        key = next((key for key in defaults if str(exc).endswith("configuration." + key)), None)
        raise ShapeError("算法配置不符合现有范围：" + str(exc), "parameters" + ("." + key if key else "")) from exc
    return config, definition


def _integer(dimensions, name, minimum=1, maximum=MAX_DIMENSION, optional=False):
    if optional and name not in dimensions:
        return None
    value = dimensions.get(name)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ShapeError(f"{name}须为{minimum}～{maximum}严格整数。", "task_dimensions." + name)
    return value


def infer_dmd(parameters, dimensions, mode):
    config, definition = _configuration("DMDReducer", parameters, dict(n_modes=None, energy_threshold=.99, dt=1.))
    features = _integer(dimensions, "features")
    samples = _integer(dimensions, "fit_samples", minimum=3, optional=True)
    declared = dimensions.get("retained_modes", "R")
    if declared != "R" and (type(declared) is not int or not 1 <= declared <= MAX_DIMENSION):
        raise ShapeError("retained_modes须为实际保留模态数整数或R。", "task_dimensions.retained_modes")
    configured = config["n_modes"]
    if configured is not None and declared != "R" and declared != configured:
        raise ShapeError("实际模态数声明与固定n_modes冲突。", "task_dimensions.retained_modes")
    rank = configured if configured is not None else declared
    try:
        plan = snapshot_dimension_plan("DMDReducer", None if rank == "R" else rank, samples=samples, features=features)
    except ValueError as exc:
        budget = "budget" in str(exc)
        raise ShapeError("DMD尺寸超出规划范围：" + str(exc), "task_dimensions" if budget else (
            "parameters.n_modes" if configured is not None else "task_dimensions.retained_modes"),
            "SHAPE_ELEMENT_BUDGET" if budget else "SHAPE_INPUT_INVALID") from exc
    if mode == "predict" and "prediction_steps" not in dimensions:
        raise ShapeError("predict须显式提供prediction_steps。", "task_dimensions.prediction_steps")
    steps = dimension(dimensions["prediction_steps"], "T", "task_dimensions.prediction_steps") if "prediction_steps" in dimensions else rank
    buffers = dict(modes=[features, rank], eigenvalues=[rank], omega=[rank], amplitudes=[rank], dt=[])
    dtypes = {key: "float32" if key == "dt" else "complex64" for key in buffers}
    ops = FunctionalShapes({}, buffers, {}, dtypes, "DMDReducer." + mode)
    field = "parameters.component_definition.configuration" if definition else "parameters.n_modes"
    if mode in {"predict", "reconstruct"}:
        step_field = "task_dimensions.prediction_steps" if "prediction_steps" in dimensions else "buffer_shapes.eigenvalues"
        index = ops.add("ArangeSteps", [steps], dtype="float32", field=step_field)
        index = ops.add("ToComplex64", [steps], index, dtype="complex64", field=step_field)
        eigenvalues = ops.add("UnsqueezeEigenvalues", [1, rank], "buffer_shapes.eigenvalues", dtype="complex64", field=field)
        index = ops.add("UnsqueezeSteps", [steps, 1], index, dtype="complex64", field=step_field)
        powers = ops.add("EigenvaluePowers", [steps, rank], eigenvalues, dtype="complex64", field=field, side={"steps": index})
        amplitudes = ops.add("UnsqueezeAmplitudes", [1, rank], "buffer_shapes.amplitudes", dtype="complex64", field=field)
        scaled = ops.add("MultiplyAmplitudes", [steps, rank], powers, dtype="complex64", field=field, side={"amplitudes": amplitudes})
        modes = ops.add("TransposeModes", [rank, features], "buffer_shapes.modes", dtype="complex64", field=field)
        output = ops.add("MatMulModes", [steps, features], scaled, dtype="complex64", field=field, side={"modes": modes})
        output = ops.add("RealPart", [steps, features], output, dtype="float32", field=field)
        output_key = "predictions" if mode == "predict" else "reconstruction"
        intermediate = {"modal_dynamics": [steps, rank]}
    elif mode == "frequencies":
        output = ops.add("ImaginaryPart", [rank], "buffer_shapes.omega", dtype="float32", field="parameters.dt")
        output = ops.add("DivideByTwoPi", [rank], output, dtype="float32", field="parameters.dt")
        output_key, intermediate = "frequencies", {}
    else:
        output = ops.add("RealPart", [rank], "buffer_shapes.omega", dtype="float32", field="parameters.dt")
        output_key, intermediate = "growth_rates", {}
    symbols, dependencies = {}, {}
    if mode in {"predict", "reconstruct"} and steps == "T":
        symbols["T"] = "从拟合起始时刻开始的预测步数，不是批量或末尾续接偏移。"
    if rank == "R":
        dependencies["R"] = f"真实DMD模态数依赖拟合，1≤R≤{plan['available_modes']}；拟合N已知时上限min(D,N-1)，不证明有效数值秩。"
        symbols.update(dependencies)
    return dict(input_shapes={}, output_shapes={output_key: ops.values[output]}, layers=ops.layers,
        buffer_shapes=buffers, buffer_dtypes=dtypes, input_dtypes={}, output_dtypes={output_key: "float32"},
        intermediate_shapes=intermediate, parameter_count=0, definition_sha256=definition["definition_sha256"] if definition else None,
        symbols=symbols, data_dependencies=dependencies, shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["DMD没有forward；predict/reconstruct输入为步数控制值，无输入张量，不加batch轴。输出从拟合起始时刻计算，不是自动续接未来区间。",
                     "reconstruct省略步数时当前源码使用eigenvalues长度即模态数R，不是fit_samples；需训练区间长度时应显式提供步数。",
                     "复数模态/特征值/频率参数按既有float32拟合路径为complex64，输出取实部为float32；不推断用户自行to(double)后的状态。",
                     "dt影响拟合后的omega及频率/增长率，离散predict用eigenvalues，不重复乘dt；改变配置不代表旧制品已重新拟合。",
                     "模态、幅值等均为buffer，0可学习参数不代表无拟合/求逆成本；未知R不填猜测值。",
                     "Shape不证明奇异值非零、复数谱数值有效、能量达标或预测稳定性；不修复或更改既有拟合/重构行为。"])


def infer_rbf(parameters, dimensions, mode):
    config, definition = _configuration("RBFLifter", parameters, dict(c=None, ridge=1e-6))
    source = _integer(dimensions, "source_points", minimum=2)
    target = _integer(dimensions, "target_points")
    coordinate = _integer(dimensions, "coordinate_dim", maximum=3)
    samples = _integer(dimensions, "fit_samples", minimum=2, optional=True)
    try:
        rbf_dimension_plan(source_points=source, target_points=target, coordinate_dim=coordinate, fit_samples=samples)
    except ValueError as exc:
        raise ShapeError("RBF尺寸超出既有规划元素预算：" + str(exc), "task_dimensions", "SHAPE_ELEMENT_BUDGET") from exc
    leading = [dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")]
    if "sequence_length" in dimensions:
        leading.append(dimension(dimensions["sequence_length"], "T", "task_dimensions.sequence_length"))
    channels = _integer(dimensions, "channels") if mode == "lift_channels" else None
    inputs = {"source_values": leading + ([source, channels] if channels is not None else [source])}
    buffers = dict(lift_operator=[target, source], source_coords=[source, coordinate], target_coords=[target, coordinate])
    dtypes = {key: "float32" for key in buffers}
    ops = FunctionalShapes(inputs, buffers, {"source_values": "float32"}, dtypes, "RBFLifter." + mode)
    field = "parameters.component_definition.configuration" if definition else "parameters.c"
    values = "input_shapes.source_values"
    if channels is not None:
        values = ops.add("TransposeSourceChannels", leading + [channels, source], values, dtype="float32", field="task_dimensions.channels")
    operator = ops.add("TransposeLiftOperator", [source, target], "buffer_shapes.lift_operator", dtype="float32", field=field)
    values = ops.add("MatMulLiftOperator", leading + ([channels, target] if channels is not None else [target]), values,
                     dtype="float32", field=field, side={"operator": operator})
    if channels is not None:
        values = ops.add("TransposeTargetChannels", leading + [target, channels], values, dtype="float32", field="task_dimensions.channels")
    symbols = {v: reason for v, reason in (("B", "调用批量，不是拟合样本数。"), ("T", "可选序列轴，不参与空间升维。")) if v in leading}
    return dict(input_shapes=inputs, output_shapes={"target_values": ops.values[values]},
        input_dtypes={"source_values": "float32"}, output_dtypes={"target_values": "float32"},
        layers=ops.layers, buffer_shapes=buffers, buffer_dtypes=dtypes, intermediate_shapes={}, parameter_count=0,
        definition_sha256=definition["definition_sha256"] if definition else None, symbols=symbols,
        data_dependencies={}, shape_status="symbolic" if symbols else "exact",
        limitations=["forward等同lift，沿最后一轴S升维；lift_channels沿倒数第二轴S升维，V通道保持不变，不把S×V展平。",
                     "模式只解释真实RBFLifter方法，不声称固定组合已开放任意调用或制品输入。",
                     "lift_operator和坐标均为float32拟合buffer，0可学习参数；不推断自行转换dtype后的模型。",
                     "自动c依赖坐标/拟合值，但不改变算子尺寸，因此不把精确Shape误标为未知维度；本接口不选择c或拟合。",
                     "fit_samples指传入拟合的二维样本行数；生产多通道(M,S,V)先转换成(M×V,S)，需填M×V而非M；省略不伪造行数。",
                     "坐标维按当前生产范围1/2/3，源点至少2；重复点、病态矩阵、数值误差及实际可用性仍需数据与拟合检查。",
                     "沿用16777216规划元素预算，不代表峰值内存；调用batch/序列/通道数仅静态声明，不分配张量。"])
