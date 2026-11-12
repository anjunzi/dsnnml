"""Pure ROM algorithm stages and reduced StateSpaceModel frequency-call Shapes."""

from dsnnml.domain.algorithm_definition import rom_dimension_plan
from dsnnml.domain.reduction_shapes import _configuration, _integer
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError, dimension


def infer_rom(component, parameters, dimensions, mode):
    defaults = dict(order=None)
    if component == "KrylovReducer":
        defaults["expansion_point"] = 0.
    config, definition = _configuration(component, parameters, defaults)
    n = _integer(dimensions, "states", minimum=2)
    m, p = (_integer(dimensions, key) for key in ("inputs", "outputs"))
    order = config["order"]
    try:
        rom_dimension_plan(component, order, states=n, inputs=m, outputs=p)
    except ValueError as exc:
        field = "parameters.order" if order >= n else "task_dimensions"
        raise ShapeError("ROM尺寸不符合现有规划：" + str(exc), field,
                         "SHAPE_ELEMENT_BUDGET" if "budget" in str(exc) else "SHAPE_INPUT_INVALID") from exc
    declared = dimensions.get("reduced_order", "R")
    if declared != "R" and (type(declared) is not int or not 1 <= declared <= order):
        raise ShapeError("reduced_order须为1～order的实际阶数或R。", "task_dimensions.reduced_order")
    fixed = component == "BalancedTruncationReducer" or order == 1
    if fixed and declared != "R" and declared != order:
        raise ShapeError("该降阶结果阶数须与order一致。", "task_dimensions.reduced_order")
    rank = order if fixed else declared
    matrices = dict(A=[rank, rank], B=[rank, m], C=[p, rank], D=[p, m])
    symbols, dependencies = {}, {}
    if rank == "R":
        dependencies["R"] = f"Krylov Arnoldi可能因范数小于1e-12提前结束，1≤R≤{order}；不是固定order，不读取矩阵猜阶数。"
        symbols.update(dependencies)
    if mode == "transfer_function":
        count = dimension(dimensions.get("frequency_points", "F"), "F", "task_dimensions.frequency_points")
        if count == "F":
            symbols["F"] = "实际传递函数调用的复频点数；不是批量、时间步或生产频率网格配置。"
        inputs, buffers = {"s": [count]}, matrices
        ops = FunctionalShapes(inputs, buffers, {"s": "complex128"}, {k: "float64" for k in buffers}, "StateSpaceModel.transfer_function")
        outputs = _transfer(ops, rank, m, p, count)
        scope = "single_call"
    else:
        inputs, buffers = dict(A=[n, n], B=[n, m], C=[p, n], D=[p, m]), {}
        ops = FunctionalShapes(inputs, buffers, {k: "float64" for k in inputs}, {}, component + ".reduce")
        outputs = _reduction(ops, component, n, m, p, rank)
        scope = "algorithm_stages"
    return dict(input_shapes=inputs, output_shapes={key: ops.values[ref] for key, ref in outputs.items()},
        input_dtypes={key: ops.dtypes["input_shapes." + key] for key in inputs},
        output_dtypes={key: ops.dtypes[ref] for key, ref in outputs.items()},
        buffer_shapes=buffers, buffer_dtypes={key: "float64" for key in buffers},
        layers=ops.layers, intermediate_shapes={}, parameter_count=0, execution_scope=scope,
        definition_sha256=definition["definition_sha256"] if definition else None,
        symbols=symbols, data_dependencies=dependencies,
        shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["reduce解释降阶算法阶段，不是神经网络forward；复合阶段标为algorithm，未冒充单一张量运算。",
                     "transfer_function解释降阶后StateSpaceModel方法，不是Reducer自身的方法；没有forward/step或自动时域仿真。",
                     "输入/缓冲区按既有ROM float64路径，频域调用转complex128；只接受一维复频点s，不扩展任意外部形状或精度。",
                     "频域循环按loop_group/repeat_count表示，各行是单频点尺寸；最后stack才形成[F,outputs,inputs]，不是批量solve。",
                     "Krylov实际阶数可能小于order；声明reduced_order不是已拟合或制品身份证明。BT成功时阶数固定order。",
                     "沿用既有SISO Krylov规划合同及16777216全阶矩阵元素预算；BT支持多输入输出，不代表内存峰值或运行许可。",
                     "不检查矩阵数值、稳定性、可控/可观性、展开点可逆性或误差；生产仍要求稳定连续系统及D=0，Shape不作批准。",
                     "仅解释矩阵产物与频域张量；reduce附带H2/H∞等报告诊断不作为网络层展开，也不推测数值验收结论。"])


def _reduction(ops, component, n, m, p, rank):
    def add(name, shape, source=None, side=None, description=None):
        ref = ops.add(name, shape, source, dtype="float64", field="parameters.order", side=side)
        if description:
            ops.layers[-1].update(operation_kind="algorithm", description_zh=description)
        return ref

    A, B, C, D = ("input_shapes." + key for key in "ABCD")
    if component == "KrylovReducer":
        b = add("SelectFirstInputColumn", [n, 1], B)
        inverse = add("ShiftedInverse", [n, n], A,
                      description="构造float64单位阵，按expansion_point计算(A−σI)的逆；不判断可逆性。")
        seed = add("InitialKrylovVector", [n, 1], inverse, {"b": b})
        seed = add("NormalizeSeed", [n, 1], seed,
                   description="v除以norm(v).clamp_min(1e-12)；零向量不会在这里被静态拒绝。")
        right = add("ArnoldiBasis", [n, rank], seed, {"inverse": inverse},
                    "从初始向量出发最多order−1轮：乘逆算子、逐已有基修正Gram-Schmidt、范数小于tol则break，否则归一化加入；最后cat为Vr。R=1时可无后续轮次。")
        left = right
    else:
        wc = add("ControllabilityGramian", [n, n], A, {"B": B},
                 "SciPy solve_continuous_lyapunov(A,−B@B.T)，内部float64。")
        wo = add("ObservabilityGramian", [n, n], A, {"C": C},
                 "SciPy solve_continuous_lyapunov(A.T,−C.T@C)。实际reduce之前还检查稳定性，Shape不执行。")
        lc = add("RegularizedCholesky", [n, n], wc, description="对Wc+1e-12*I作下三角Cholesky；稳定性并不替代可分解性检查。")
        lo = add("RegularizedCholesky", [n, n], wo, description="对Wo+1e-12*I作下三角Cholesky。")
        cross = add("GramianSquareRootProduct", [n, n], lo, {"Lc": lc}, "计算Lo.T@Lc。")
        sv = add("SingularValueDecomposition", [n], cross,
                 description="NumPy SVD返回U、奇异值sv、Vh；本行主输出为sv，两个矩阵列为additional_output_shapes，不复制执行SVD。")
        row = ops.layers[-1]
        row["additional_output_shapes"] = dict(U=[n, n], Vh=[n, n])
        row["additional_output_dtypes"] = dict(U="float64", Vh="float64")
        refs = {}
        for name in ("U", "Vh"):
            ref = f"layers[{row['index']}].additional_output_shapes.{name}"
            ops.values[ref], ops.dtypes[ref] = [n, n], "float64"
            refs[name] = ref
        scale = add("InverseSqrtSingularValues", [rank, rank], sv,
                    description="取前order个奇异值，sqrt、取倒数并构造对角矩阵；不证明非零。")
        right = add("RightBalancingTransform", [n, rank], lc, {"Vh": refs["Vh"], "scale": scale},
                    "Tr=Lc@Vh.T[:,:order]@diag(1/sqrt(sv[:order]))。")
        left = add("LeftBalancingTransform", [n, rank], lo, {"U": refs["U"], "scale": scale},
                   "Tl=Lo@U[:,:order]@diag(1/sqrt(sv[:order]))。")
    transposed = add("TransposeLeftBasis", [rank, n], left)
    temp = add("ProjectAOnLeft", [rank, n], transposed, {"A": A})
    ar = add("ProjectAOnRight", [rank, rank], temp, {"right_basis": right})
    br = add("ProjectB", [rank, m], transposed, {"B": B})
    cr = add("ProjectC", [p, rank], C, {"right_basis": right})
    dr = add("PreserveFeedthrough", [p, m], D)
    ops.layers[-1]["description_zh"] = "D原样传递，不新增数学运算；生产数值检查仍要求D=0。"
    return dict(A=ar, B=br, C=cr, D=dr)


def _transfer(ops, rank, m, p, count):
    def add(name, shape, source=None, side=None, loop=False):
        ref = ops.add(name, shape, source, dtype="complex128", field="task_dimensions.frequency_points", side=side)
        if loop:
            ops.layers[-1].update(loop_group="frequency_points", repeat_count=count)
        return ref

    s = add("AsComplexFrequency", [count], "input_shapes.s")
    s = add("FlattenFrequency", [count], s)
    converted = {key: add("ToComplex" + key, shape, "buffer_shapes." + key) for key, shape in
                 (("A", [rank, rank]), ("B", [rank, m]), ("C", [p, rank]), ("D", [p, m]))}
    eye = add("ComplexIdentity", [rank, rank])
    sv = add("IterateFrequency", [], s, loop=True)
    matrix = add("ScaleIdentity", [rank, rank], sv, {"identity": eye}, loop=True)
    matrix = add("SubtractStateMatrix", [rank, rank], matrix, {"A": converted["A"]}, loop=True)
    solved = add("SolveFrequencySystem", [rank, m], matrix, {"B": converted["B"]}, loop=True)
    out = add("ApplyOutputMatrix", [p, m], converted["C"], {"solution": solved}, loop=True)
    out = add("AddFeedthrough", [p, m], out, {"D": converted["D"]}, loop=True)
    out = add("StackFrequencyResponses", [count, p, m], out)
    ops.layers[-1]["description_zh"] = "汇集frequency_points循环的全部输出列表后stack；主输入形状是每次迭代的[p,m]，不是仅堆叠最后一项。"
    return {"response": out}
