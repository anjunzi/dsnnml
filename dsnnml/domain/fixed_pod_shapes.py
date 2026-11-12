"""Fixed POD projection/build/calls, without reading or constructing arrays."""

import math

from dsnnml.domain.fixed_pod_geometry import projection_dimensions_valid, projection_rollout_cost
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError, dimension


def infer_projection(parameters, dimensions, mode):
    if set(parameters) != {"sample_period_seconds"}:
        raise ShapeError("固定基底投影仅接收必填sample_period_seconds，不接受POD拟合配置或派生定义。", "parameters.sample_period_seconds")
    dt = parameters["sample_period_seconds"]
    try:
        valid_period = type(dt) in (float, int) and dt > 0 and math.isfinite(dt)
    except OverflowError:
        valid_period = False
    if not valid_period:
        raise ShapeError("固定采样周期须为有限正数秒。", "parameters.sample_period_seconds")
    values = []
    for key, bound in (("states", 2048), ("pod_modes", 256), ("inputs", 128), ("outputs", 512)):
        value = dimensions.get(key)
        if type(value) is not int or not 1 <= value <= bound:
            raise ShapeError(f"{key}须显式为1～{bound}整数；使用已有固定基底，不自动拟合或猜秩。", "task_dimensions." + key)
        values.append(value)
    n, r, m, p = values
    if not projection_dimensions_valid(n, r, m, p):
        raise ShapeError("固定POD阶数不得超过全阶状态数。", "task_dimensions.pod_modes")
    buffers = dict(basis=[n, r], mean=[n], A=[r, r], B=[r, m], C=[p, r], D=[p, m],
                   drift=[r], output_offset=[p], step_A=[r, r], step_B=[r, m], step_drift=[r])
    leading = [dimension(dimensions["batch"], "B", "task_dimensions.batch")] if "batch" in dimensions else []
    steps = None
    if mode == "project":
        inputs = dict(A=[n, n], B=[n, m], C=[p, n], D=[p, m], basis=[n, r], mean=[n])
        buffers = {}
    elif mode == "rollout":
        steps = dimensions.get("trajectory_steps")
        if type(steps) is not int or not 1 <= steps <= 10000:
            raise ShapeError("trajectory_steps须显式为1～10000整数，以校验原轨迹预算。", "task_dimensions.trajectory_steps")
        cost = projection_rollout_cost(steps, n, r, m, p)
        if cost["return_elements"] > 1048576 or steps * m > 1048576 or cost["multiply_adds"] > 50000000:
            raise ShapeError("轨迹超出现有1048576元素或5000万乘加预算。", "task_dimensions.trajectory_steps", "SHAPE_ELEMENT_BUDGET")
        inputs = dict(initial_state=[n], controls=[steps, m], times_seconds=[steps + 1])
    else:
        inputs = {"state": leading + [n]} if mode == "encode" else {"coefficients": leading + [r]}
        if mode in {"derivative", "output", "step"}:
            inputs["control"] = leading + [m]
        if leading and type(leading[0]) is int and any(math.prod(shape) > 1048576 for shape in inputs.values()):
            raise ShapeError("调用输入数组超过原1048576元素预算。", "task_dimensions.batch", "SHAPE_ELEMENT_BUDGET")
    ops = FunctionalShapes(inputs, buffers, {key: "float64" for key in inputs},
                           {key: "float64" for key in buffers}, "project_pod_lti" if mode == "project" else "ProjectedPODLTI." + mode)
    if mode == "project":
        out = _project(ops, n, r, m, p)
    elif mode == "rollout":
        out = _rollout(ops, n, r, m, p, steps)
    else:
        key = {"encode": "coefficients", "decode": "state", "derivative": "coefficient_derivative", "output": "output", "step": "next_coefficients"}[mode]
        out = {key: _call(ops, mode, leading, n, r, m, p,
                         "input_shapes.state" if mode == "encode" else "input_shapes.coefficients", "input_shapes.control")}
    symbolic = bool(leading and leading[0] == "B")
    return dict(input_shapes=inputs, output_shapes={key: ops.values[ref] for key, ref in out.items()},
        input_dtypes={key: "float64" for key in inputs}, output_dtypes={key: "float64" for key in out},
        buffer_shapes=buffers, buffer_dtypes={key: "float64" for key in buffers}, layers=ops.layers,
        parameter_count=0, intermediate_shapes={}, definition_sha256=None,
        symbols={"B": "相同的二维调用批量，状态/系数与控制不隐式广播；整数绑定后仍须校验真实数组。"} if symbolic else {},
        data_dependencies={}, shape_status="symbolic" if symbolic else "exact",
        execution_scope="algorithm_stages" if mode in {"project", "rollout"} else "single_call",
        limitations=["PODProjection是固定基底连续源算子投影，不是POD拟合、采样辨识或神经网络forward。固定秩须显式给出，不用能量阈值猜数。",
                     "buffer_shapes表示持有的只读NumPy数组，不是nn.Module注册缓冲区；全路径float64，可学习参数为0，不代表无计算。",
                     "project包含均值引起的drift/output_offset与增广矩阵指数；step是固定周期零阶保持，不是欧拉近似。",
                     "encode/decode/derivative/output/step省略batch为向量，显式batch为二维批；不支持序列三维或状态/控制广播。",
                     "rollout为单条开环轨迹：T控制、T+1状态/系数、T起点输出；初态投影一次，不使用参考状态驱动、不补终端控制。",
                     "rollout循环按call_group及loop_group/repeat_count解释，z[index]由前一步或初态传入，报告不展开T份图；算法复合行有description_zh。",
                     "尺寸/预算复用既有规则，不验证实际数组有限性、基底正交、稳定性、时间网格、单位及制品身份，不保证预测误差。",
                     "evaluate_trajectory的误差指标与身份摘要等非数组结果不作层展开；本报告不执行构建、推进、拟合或验收。"])


def _add(ops, name, shape, source=None, side=None, description=None):
    ref = ops.add(name, shape, source, dtype="float64", field="parameters.sample_period_seconds", side=side)
    if description:
        ops.layers[-1].update(operation_kind="algorithm", description_zh=description)
    return ref


def _project(ops, n, r, m, p):
    A, B, C, D, V, mean = ("input_shapes." + key for key in ("A", "B", "C", "D", "basis", "mean"))
    def projected(name, first, first_shape, last, shape):
        vt = _add(ops, "TransposeBasis", [r, n], V)
        part = _add(ops, name + "Left", first_shape, vt, {"right": first})
        return _add(ops, name, shape, part, {"right": last}) if last else part
    ar = projected("ProjectStateMatrix", A, [r, n], V, [r, r])
    br = projected("ProjectControlMatrix", B, [r, m], None, [r, m])
    cr = _add(ops, "ProjectOutputMatrix", [p, r], C, {"basis": V})
    drift = projected("ProjectMeanDrift", A, [r, n], mean, [r])
    offset = _add(ops, "MeanOutputOffset", [p], C, {"mean": mean})
    width = r + m + 1
    augmented = _add(ops, "AssembleAugmentedGenerator", [width, width], ar, {"B": br, "drift": drift},
                     "零初始化(r+m+1)方阵，将Ar/Br/drift填入首r行，其余行保持零。")
    scaled = _add(ops, "ScaleByPeriod", [width, width], augmented)
    sampled = _add(ops, "MatrixExponential", [width, width], scaled)
    step_a = _add(ops, "SliceStepStateMatrix", [r, r], sampled)
    step_b = _add(ops, "SliceStepControlMatrix", [r, m], sampled)
    step_drift = _add(ops, "SliceStepDrift", [r], sampled)
    return dict(basis=V, mean=mean, A=ar, B=br, C=cr, D=D, drift=drift, output_offset=offset,
                step_A=step_a, step_B=step_b, step_drift=step_drift)


def _call(ops, mode, leading, n, r, m, p, state, control):
    def add(name, shape, source=None, side=None):
        return _add(ops, name, shape, source, side)
    if mode == "encode":
        centered = add("SubtractMean", leading + [n], state, {"mean": "buffer_shapes.mean"})
        return add("ProjectCoefficients", leading + [r], centered, {"basis": "buffer_shapes.basis"})
    if mode == "decode":
        basis = add("TransposeBasis", [r, n], "buffer_shapes.basis")
        field = add("ReconstructCenteredState", leading + [n], state, {"basis": basis})
        return add("RestoreMean", leading + [n], field, {"mean": "buffer_shapes.mean"})
    matrix, drive, bias, width = {"derivative": ("A", "B", "drift", r),
        "output": ("C", "D", "output_offset", p), "step": ("step_A", "step_B", "step_drift", r)}[mode]
    transposed = add("TransposeStateOperator", [r, width], "buffer_shapes." + matrix)
    left = add("ApplyStateOperator", leading + [width], state, {"operator": transposed})
    transposed = add("TransposeControlOperator", [m, width], "buffer_shapes." + drive)
    right = add("ApplyControlOperator", leading + [width], control, {"operator": transposed})
    joined = add("SumStateAndControl", leading + [width], left, {"control_term": right})
    return add("AddAffineOffset", leading + [width], joined, {"offset": "buffer_shapes." + bias})


def _rollout(ops, n, r, m, p, steps):
    z = _call(ops, "encode", [], n, r, m, p, "input_shapes.initial_state", "")
    history = _add(ops, "InitializeCoefficientHistory", [steps + 1, r], z,
                   description="分配z[T+1,r]，首行写入编码初态；后续行在循环中填充，未填部分不是有效预测。")
    y = _add(ops, "AllocateOutputs", [steps, p], description="分配outputs[T,p]，将在循环中依次填充。")
    start = len(ops.layers)
    state = _add(ops, "ReadCurrentCoefficients", [r], history,
                 description="第index轮读取z[index]；首轮来自初态，其余来自前轮step写入，不重用初始状态。")
    control = _add(ops, "ReadIntervalControl", [m], "input_shapes.controls")
    ops.group = "ProjectedPODLTI.rollout.output"
    output = _call(ops, "output", [], n, r, m, p, state, control)
    y = _add(ops, "WriteIntervalOutput", [steps, p], y, {"value": output}, "写outputs[index]，输出在推进前计算。")
    ops.group = "ProjectedPODLTI.rollout.step"
    next_state = _call(ops, "step", [], n, r, m, p, state, control)
    history = _add(ops, "WriteNextCoefficients", [steps + 1, r], history, {"value": next_state}, "写z[index+1]供下一轮读取；循环携带同一历史数组，不创建第二份轨迹。")
    for row in ops.layers[start:]:
        row.update(loop_group="trajectory_intervals", repeat_count=steps)
    ops.group = "ProjectedPODLTI.rollout.decode"
    states = _call(ops, "decode", [steps + 1], n, r, m, p, history, "")
    output_times = _add(ops, "SliceLeftEndpointTimes", [steps], "input_shapes.times_seconds")
    initial = _add(ops, "FirstReconstructedState", [n], states)
    residual = _add(ops, "InitialProjectionResidual", [n], "input_shapes.initial_state", {"reconstructed_initial": initial})
    return dict(times_seconds="input_shapes.times_seconds", coefficients=history, states=states, outputs=y,
                output_times_seconds=output_times, initial_projection_residual=residual)
