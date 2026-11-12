"""Fixed-basis sampled identification: pure dimensions, not numerical rank evidence."""

import math

from dsnnml.domain.fixed_pod_geometry import (
    identification_fit_cost,
    identification_rollout_cost,
    projection_dimensions_valid,
)
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError


def infer_identification(parameters, dimensions, mode):
    if set(parameters) != {"sample_period_seconds"}:
        raise ShapeError("采样辨识仅接收必填sample_period_seconds，不接受拟合基底配置或派生定义。", "parameters")
    dt = parameters["sample_period_seconds"]
    try:
        valid = type(dt) in (float, int) and dt > 0 and math.isfinite(dt)
    except OverflowError:
        valid = False
    if not valid:
        raise ShapeError("固定采样周期须为有限正数秒。", "parameters.sample_period_seconds")
    values = []
    for key, limit in (("states", 2048), ("pod_modes", 256), ("inputs", 128), ("outputs", 512)):
        value = dimensions.get(key)
        if type(value) is not int or not 1 <= value <= limit:
            raise ShapeError(f"{key}须显式为1～{limit}整数，不拟合或猜测固定基底阶数。", "task_dimensions." + key)
        values.append(value)
    n, r, m, p = values
    if not projection_dimensions_valid(n, r, m, p):
        raise ShapeError("固定POD阶数不得超过全阶状态数。", "task_dimensions.pod_modes")
    held = dict(basis=[n, r], mean=[n], A=[r, r], B=[r, m], drift=[r], C=[p, r], D=[p, m], output_offset=[p])
    if mode == "identify":
        steps = dimensions.get("training_trajectory_steps")
        if (not isinstance(steps, list) or not 1 <= len(steps) <= 128
                or any(type(v) is not int or not 1 <= v <= 10000 for v in steps)):
            raise ShapeError("training_trajectory_steps须为1～128项列表，每项为该独立训练轨迹的1～10000个控制区间。", "task_dimensions.training_trajectory_steps")
        cost = identification_fit_cost(steps, n, r, m, p)
        if (cost["rows"] > 10000 or cost["input_elements"] > 1048576
                or max(cost["multiply_adds"], cost["basis_multiply_adds"]) > 50000000):
            raise ShapeError("辨识输入、基底正交或最小二乘超过既有预算。", "task_dimensions", "SHAPE_ELEMENT_BUDGET")
        if cost["rows"] < cost["width"]:
            raise ShapeError("有效转移数须不小于r+m+1；数量满足仍不保证可辨识。", "task_dimensions.training_trajectory_steps")
        inputs = dict(basis=[n, r], mean=[n])
        for index, count in enumerate(steps):
            prefix = f"trajectories[{index}]."
            inputs.update({prefix + "states": [count + 1, n], prefix + "controls": [count, m],
                           prefix + "outputs": [count, p], prefix + "times_seconds": [count + 1]})
        buffers = {}
    else:
        steps = dimensions.get("trajectory_steps")
        if type(steps) is not int or not 1 <= steps <= 10000:
            raise ShapeError("trajectory_steps须为1～10000整数，不接受符号T。", "task_dimensions.trajectory_steps")
        cost = identification_rollout_cost(steps, n, r, m, p)
        if cost["return_elements"] > 1048576 or steps * m > 1048576 or cost["multiply_adds"] > 50000000:
            raise ShapeError("辨识预测超过既有元素或运算预算。", "task_dimensions.trajectory_steps", "SHAPE_ELEMENT_BUDGET")
        inputs = dict(initial_state=[n], controls=[steps, m], times_seconds=[steps + 1])
        buffers = held
    ops = FunctionalShapes(inputs, buffers, {k: "float64" for k in inputs}, {k: "float64" for k in buffers},
                           "identify_pod_dynamics" if mode == "identify" else "IdentifiedPOD.rollout")
    out = _identify(ops, n, r, m, p, steps) if mode == "identify" else _rollout(ops, n, r, m, p, steps)
    return dict(input_shapes=inputs, input_dtypes={k: "float64" for k in inputs},
        output_shapes={k: ops.values[ref] for k, ref in out.items()}, output_dtypes={k: "float64" for k in out},
        buffer_shapes=buffers, buffer_dtypes={k: "float64" for k in buffers}, layers=ops.layers,
        parameter_count=0, definition_sha256=None, intermediate_shapes={}, symbols={}, data_dependencies={},
        shape_status="exact", execution_scope="algorithm_stages",
        limitations=["固定基底采样辨识仅identify与rollout；无forward/encode/step等独立方法，不做POD拟合或连续时间转换。",
                     "identify逐条构造[z[k],u[k],1]与[z[k+1],y[k]]再纵向拼接，绝不跨独立轨迹配对；所有输入轨迹都是训练数据。",
                     "列缩放最小二乘rcond=1e-8，成功须设计矩阵满列秩、条件数≤1e8；不静默正则化。精确尺寸不证明数值秩、激励、收敛或稳定性。",
                     "最小二乘行只展示使用的weights及singular数组；未使用的残差返回、整数rank和身份摘要不展开。输出算子尺寸以通过数值校验为前提。",
                     "fit.coefficient_rmse/output_rmse是训练残差，不是独立轨迹自由预测误差或生产准入；本接口不实际辨识。",
                     "rollout是单条离散开环预测，T控制、T+1系数/状态、T起点输出，不使用参考状态驱动；无output_times_seconds/initial_projection_residual返回。",
                     "循环按loop_group/repeat_count解释，读取前轮写入的系数；没有矩阵指数、step_A或欧拉近似。",
                     "全路径float64；buffer_shapes为持有的只读NumPy数组，不是nn.Module buffer，可学习参数0不代表没有拟合成本。",
                     "尺寸/预算不验证真实数组有限性、正交性、时间网格、单位、数据独立性及制品身份；交付服务另有整体请求预算。",
                     "evaluate_trajectory的误差指标不展开；不读取数据、不构造模型、不创建订单/Run、不训练。"])


def _add(ops, name, shape, source=None, side=None, description=None):
    ref = ops.add(name, shape, source, side=side, dtype="float64", field="task_dimensions")
    if description:
        ops.layers[-1].update(operation_kind="algorithm", description_zh=description)
    return ref


def _identify(ops, n, r, m, p, steps):
    designs, targets = {}, {}
    width, rows = r + m + 1, sum(steps)
    for index, count in enumerate(steps):
        ops.group = f"identify_pod_dynamics.trajectories[{index}]"
        base = f"input_shapes.trajectories[{index}]."
        centered = _add(ops, "SubtractMean", [count + 1, n], base + "states", {"mean": "input_shapes.mean"})
        z = _add(ops, "ProjectCoefficients", [count + 1, r], centered, {"basis": "input_shapes.basis"})
        current = _add(ops, "SliceCurrentCoefficients", [count, r], z)
        following = _add(ops, "SliceNextCoefficients", [count, r], z)
        ones = _add(ops, "OnesAffineColumn", [count])
        designs[str(index)] = _add(ops, "ColumnStackDesign", [count, width], current,
                                   {"controls": base + "controls", "ones": ones})
        targets[str(index)] = _add(ops, "ColumnStackTargets", [count, r + p], following, {"outputs": base + "outputs"})
    ops.group = "identify_pod_dynamics.fit"
    q = _add(ops, "StackIndependentDesigns", [rows, width], side=designs)
    target = _add(ops, "StackIndependentTargets", [rows, r + p], side=targets)
    absolute = _add(ops, "AbsoluteDesign", [rows, width], q)
    scale = _add(ops, "ColumnMaximum", [width], absolute)
    scaled = _add(ops, "ScaleDesignColumns", [rows, width], q, {"scale": scale})
    weights = _add(ops, "FullRankLeastSquares", [width, r + p], scaled, {"target": target},
                   "np.linalg.lstsq(rcond=1e-8)，仅展示使用的数组；实际核验满列秩和条件数≤1e8后才继续，无正则化回退。")
    ops.layers[-1].update(additional_output_shapes={"singular": [width]}, additional_output_dtypes={"singular": "float64"})
    expanded = _add(ops, "ExpandColumnScale", [width, 1], scale)
    weights = _add(ops, "UndoColumnScaling", [width, r + p], weights, {"scale": expanded})
    prediction = _add(ops, "TrainingPrediction", [rows, r + p], q, {"weights": weights})
    error = _add(ops, "TrainingResidual", [rows, r + p], prediction, {"target": target})
    square = _add(ops, "SquaredResidual", [rows, r + p], error)
    mse = _add(ops, "MeanSquaredResidual", [r + p], square)
    rmse = _add(ops, "RootMeanSquaredResidual", [r + p], mse)
    out = dict(basis="input_shapes.basis", mean="input_shapes.mean")
    for name, shape, transposed in (("A", [r, r], True), ("B", [m, r], True), ("drift", [r], False),
                                    ("C", [r, p], True), ("D", [m, p], True), ("output_offset", [p], False)):
        part = _add(ops, "SliceWeights:" + name, shape, weights)
        out[name] = _add(ops, "TransposeOperator:" + name, list(reversed(shape)), part) if transposed else part
    out["fit.coefficient_rmse"] = _add(ops, "SliceCoefficientRMSE", [r], rmse)
    out["fit.output_rmse"] = _add(ops, "SliceOutputRMSE", [p], rmse)
    return out


def _rollout(ops, n, r, m, p, steps):
    history = _add(ops, "AllocateCoefficientHistory", [steps + 1, r],
                   description="分配z[T+1,r]，未填充部分不是有效预测。")
    y = _add(ops, "AllocateOutputs", [steps, p], description="分配y[T,p]，逐轮写入起点输出。")
    centered = _add(ops, "SubtractMean", [n], "input_shapes.initial_state", {"mean": "buffer_shapes.mean"})
    z = _add(ops, "ProjectInitialCoefficients", [r], centered, {"basis": "buffer_shapes.basis"})
    history = _add(ops, "WriteInitialCoefficients", [steps + 1, r], history, {"value": z},
                   description="z[0]写入编码初态，其余行随后循环填充。")
    start = len(ops.layers)
    state = _add(ops, "ReadCurrentCoefficients", [r], history,
                 description="读取z[index]，首轮来自初态，后续来自前轮写入；不是每轮重用初态。")
    control = _add(ops, "ReadIntervalControl", [m], "input_shapes.controls")
    for name, matrix, drive, bias, size in (("output", "C", "D", "output_offset", p), ("next", "A", "B", "drift", r)):
        left = _add(ops, "ApplyStateOperator:" + name, [size], "buffer_shapes." + matrix, {"coefficients": state})
        right = _add(ops, "ApplyControlOperator:" + name, [size], "buffer_shapes." + drive, {"control": control})
        total = _add(ops, "SumTerms:" + name, [size], left, {"control_term": right})
        value = _add(ops, "AddAffineOffset:" + name, [size], total, {"offset": "buffer_shapes." + bias})
        if name == "output":
            y = _add(ops, "WriteIntervalOutput", [steps, p], y, {"value": value}, "写y[index]，在状态推进之前计算。")
        else:
            history = _add(ops, "WriteNextCoefficients", [steps + 1, r], history, {"value": value},
                           "写z[index+1]供下轮读取；循环携带同一历史数组。")
    for row in ops.layers[start:]:
        row.update(loop_group="trajectory_intervals", repeat_count=steps)
    basis = _add(ops, "TransposeBasis", [r, n], "buffer_shapes.basis")
    states = _add(ops, "ReconstructCenteredStates", [steps + 1, n], history, {"basis": basis})
    states = _add(ops, "RestoreMean", [steps + 1, n], states, {"mean": "buffer_shapes.mean"})
    return dict(coefficients=history, states=states, outputs=y, times_seconds="input_shapes.times_seconds")
