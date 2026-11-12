"""Pure explanations of existing blackbox algebraic residuals, not new physics."""

import math

from dsnnml.domain.blackbox_rules import blackbox_rule_bindings, candidate_blackbox_rule_plan
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError, dimension


def blackbox_constraint_shapes(equations, input_variables, output_variables, *, batch="B",
                              sequence_length="T", weight=.1, strict=False, source_field="physics"):
    """Explain physical-unit sequence predictions and the existing bundle calls.

    Strict selects the real candidate/custom-definition factory contract. It is
    not an execution permission. The graph caller must derive it from the recipe.
    """
    batch = dimension(batch, "B", "task_dimensions.batch")
    time = dimension(sequence_length, "T", "parameters.seq_len")
    if type(strict) is not bool:
        raise ShapeError("规则解析模式必须明确为普通或严格候选。", source_field)
    for names, field in ((input_variables, "input_variables"), (output_variables, "output_variables")):
        if (not isinstance(names, list) or not 1 <= len(names) <= 256
                or any(not isinstance(n, str) or not n or n != n.strip() for n in names)
                or len(set(names)) != len(names)):
            raise ShapeError("变量须为1～256项非空、不重复且规范化的有序名称。", "parameters." + field)
    if (not isinstance(equations, list) or len(equations) > 128
            or any(not isinstance(n, str) or not n or n != n.strip() for n in equations)):
        raise ShapeError("规则须为最多128项规范化的非空名称列表。", source_field + ".equations")
    try:
        valid_weight = type(weight) in (int, float) and math.isfinite(weight) and weight >= 0
    except OverflowError:
        valid_weight = False
    if not valid_weight:
        raise ShapeError("普通规则权重须有限非负；候选规则另须严格为正。", source_field + ".lambda_pde")
    if strict:
        try:
            bindings, training = candidate_blackbox_rule_plan(equations, weight, input_variables, output_variables)
        except ValueError as exc:
            raise ShapeError("严格黑匣规则不符合原合同：" + str(exc), source_field) from exc
        warnings = []
    else:
        bindings, warnings = blackbox_rule_bindings(equations, input_variables, output_variables)
        training = [b["equation"] for b in bindings]
    inputs = dict(inputs=[batch, time, len(input_variables)], predictions=[batch, time, len(output_variables)])
    constants = dict(margin_K=50., cp=1100., lhv=42.8e6, eta_b=.98, far_min=.005, far_max=.04, eps=1e-6,
                     lambda_pde=weight)
    ops = FunctionalShapes(inputs, {k: [] for k in constants}, {k: "float32" for k in inputs},
                           {k: "float32" for k in constants}, "residual")
    conditions, columns, outputs, formulations = {}, {}, {}, {}
    active_condition = None

    def add(op, shape, source=None, side=None, dtype="float32", explanation=None):
        ref = ops.add(op, shape, source, side=side, dtype=dtype, field=source_field)
        if explanation:
            ops.layers[-1]["description_zh"] = explanation
        if active_condition:
            conditions[ref] = active_condition
        return ref

    def binary(op, a, b, shape):
        return add(op, shape, a, {"right": b})

    def scalar(name):
        return "buffer_shapes." + name

    for binding in bindings:
        name, indices = binding["equation"], binding["kwargs"]
        ops.group = name
        columns[name] = {}
        span = [batch, time]

        def select(variable, prediction=False, last=False):
            index = indices[variable + "_idx"]
            names = output_variables if prediction else input_variables
            if index is None or not 0 <= index < len(names):
                raise ShapeError("原规则位置回退将越过输入变量轴，不能推导为有效。", source_field + ".equations")
            source = "predictions" if prediction else "inputs"
            key = source + "." + variable
            columns[name][key] = dict(index=index, variable_name=names[index])
            return add("SelectLastVariable." + key if last else "SelectVariable." + key,
                       [batch] if last else span, "input_shapes." + source,
                       explanation=f"按末轴索引{index}读取实际变量{names[index]}。" + ("只取序列最后一步。" if last else "保留批与时间轴。"))

        if name == "temperature_bound":
            t3, t4 = select("T3"), select("T4", True)
            margin = binary("Add", t3, scalar("margin_K"), span)
            delta = binary("Subtract", margin, t4, span)
            positive = add("ReLU", span, delta)
            residual = add("MeanAll", [], positive)
            formulations[name] = "mean(relu(T3+50K-T4))，同时规约批和时间轴；不是完整能量方程。"
        elif name == "mass_conservation":
            fuel = select("Wf")
            negative = add("Negate", span, fuel)
            positive = add("ReLU", span, negative)
            residual = add("MeanAll", [], positive)
            formulations[name] = "mean(relu(-Wf))只检查输入燃油非负，不依赖预测；候选/保存定义只作诊断。"
        elif name == "thrust_monotonicity":
            thrust, fuel = select("F", True, True), select("Wf", last=True)
            zero = None
            if batch == 1 or batch == "B":
                active_condition = "B < 2" if batch == "B" else None
                zero = add("NewScalarZero", [], "input_shapes.predictions")
            if batch != 1:
                active_condition = "B >= 2" if batch == "B" else None
                order = add("Argsort", [batch], fuel, dtype="int64")
                sorted_thrust = binary("Gather", thrust, order, [batch])
                pairs = ["B-1" if batch == "B" else batch - 1]
                before = add("SliceAllButLast", pairs, sorted_thrust)
                after = add("SliceAllButFirst", pairs, sorted_thrust)
                delta = binary("Subtract", before, after, pairs)
                positive = add("ReLU", pairs, delta)
                residual = add("MeanAll", [], positive)
            else:
                residual = zero
            active_condition = None
            if batch == "B":
                residual = binary("SelectBatchBranch", residual, zero, [])
                ops.layers[-1].update(operation_kind="algorithm",
                    description_zh="B>=2取主分支均值，否则只返回零；不执行另一分支，不对空相邻对取均值。")
            formulations[name] = "每窗只取末步，按批内Wf排序检查相邻推力倒序；B<2返回零，不是沿时间轴单调。"
        elif name == "sfc_consistency":
            thrust, sfc, fuel = select("F", True), select("SFC", True), select("Wf")
            product = binary("Multiply", thrust, sfc, span)
            delta = binary("Subtract", product, fuel, span)
            numerator = add("Abs", span, delta)
            denominator = binary("Add", add("Abs", span, fuel), scalar("eps"), span)
            residual = add("MeanAll", [], binary("Divide", numerator, denominator, span))
            formulations[name] = "mean(abs(F*SFC-Wf)/(abs(Wf)+1e-6))；当前工厂未启用log_space，不按类注释虚构对数训练。"
        else:
            t4, t3 = select("T4", True), select("T3")
            delta = binary("Subtract", t4, t3, span)
            enthalpy = binary("Multiply", scalar("cp"), delta, span)
            if indices["W_air_idx"] is not None:
                fuel, air = select("Wf"), select("W_air")
                heat = binary("Multiply", binary("Multiply", fuel, scalar("lhv"), span), scalar("eta_b"), span)
                absorbed = binary("Multiply", air, enthalpy, span)
                numerator = add("Abs", span, binary("Subtract", heat, absorbed, span))
                denominator = binary("Add", add("Abs", span, absorbed), scalar("eps"), span)
                violation = binary("Divide", numerator, denominator, span)
                formulations[name] = "mean(abs(Wf*LHV*eta-W_air*cp*(T4-T3))/(abs(W_air*cp*(T4-T3))+eps))；要求一致单位及稳态适用性。"
            else:
                denominator = binary("Add", binary("Multiply", scalar("lhv"), scalar("eta_b"), []), scalar("eps"), [])
                far = binary("Divide", enthalpy, denominator, span)
                below = add("ReLU", span, binary("Subtract", scalar("far_min"), far, span))
                above = add("ReLU", span, binary("Subtract", far, scalar("far_max"), span))
                violation = binary("Add", below, above, span)
                formulations[name] = "温升反算油气比，惩罚低于0.005/高于0.04部分；缺空气流量，不是严格能量平衡。"
            residual = add("MeanAll", [], violation)
        outputs[name] = residual
    enabled = bool(training and weight > 0)
    training_outputs = {}
    if enabled:
        ops.group = "training_penalty"
        refs = [outputs[name] for name in training]
        stacked = add("Stack", [len(refs)], refs[0], {str(i): r for i, r in enumerate(refs[1:], 1)})
        unweighted = add("Sum", [], stacked)
        weighted = binary("Multiply", unweighted, scalar("lambda_pde"), [])
        training_outputs = dict(unweighted=unweighted, weighted=weighted)
    return dict(contract="blackbox-residual-shapes-v1", mode="training_and_diagnostics", strict_rules=strict,
        input_shapes=inputs, buffer_shapes={k: [] for k in constants}, constants=constants,
        layers=ops.layers, layer_conditions=conditions, variable_bindings=columns,
        diagnostic_sources=outputs, training_sources=training_outputs,
        output_shapes={k: [] for k in outputs}, training_output_shapes={k: [] for k in training_outputs},
        requested_equations=list(equations), resolved_equations=list(outputs), training_equations=training,
        penalty_enabled=enabled, parameter_count=0, warnings=warnings, formulations=formulations,
        limitations=["只解释原工厂选用的固定代数规则；无任意PDE、单位换算、RAR或动态权重，不授予训练权限。",
            "输入和预测均为物理单位序列[B,T,F/K]；模型内反归一化已完成，不对归一化输出直接计算这些残差。",
            "layers按call_group分别解释诊断/惩罚，训练与测试不是一次调用；训练只在penalty_enabled时计算training_equations。",
            "测试诊断用完整测试窗口集合；批内末步排序的训练惩罚均值不等于整测试集排序诊断。",
            "constants为既有Python标量默认值，不是可学习参数或注册buffer；这里只记录尺寸和值，不实例化规则。",
            "layer_conditions只控制B符号下的推力两分支；未激活分支不执行，B-1仅在B>=2分支有效。",
            "普通路径保持规则去重/缺变量跳过并显式列warnings；严格候选不允许跳过，输入非负只作诊断。",
            "普通能量规则缺Wf且存在W_air时仍使用原位置2回退，variable_bindings暴露实际列；不证明物理变量正确。",
            "没有读取数据、验证数值/单位或创建模型；尺寸正确不证明残差适用、数据有效或训练可受理。"])
