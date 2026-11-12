"""Actual scalar-field residual arithmetic, not a new PDE execution engine."""

from dsnnml.domain.fixed_field_rules import fixed_field_rule_names
from dsnnml.domain.shape_operations import FunctionalShapes


def field_constraint_shapes(spec, *, batch, n_rings, n_sectors, source_field):
    physics = dict(enabled=True, equations=spec["equations"], lambda_pde=spec.get("lambda_pde", .1),
                   weight_strategy=spec.get("weight_strategy", "fixed"))
    names = fixed_field_rule_names(physics, n_rings=n_rings, n_sectors=n_sectors, n_vars=1)
    width = n_rings * n_sectors
    inputs = {"field": [batch, width]}
    buffers = {"area_weights": [width], "adjacency": [width, width], "lambda_pde": []}
    ops = FunctionalShapes(inputs, buffers, {"field": "float32"}, {k: "float32" for k in buffers}, "training_residual")
    outputs, formulations = {}, {}
    def add(operation, shape, source, **kwargs):
        return ops.add(operation, shape, source, dtype="float32", field=source_field, **kwargs)
    for name in names:
        ops.group = name
        if name == "mass_conservation":
            weight = add("MatchFieldDeviceAndDtype", [width], "buffer_shapes.area_weights")
            weighted = add("MultiplyAreaWeights", [batch, width], "input_shapes.field", side={"weights": weight})
            net = add("SumFieldAxis", [batch], weighted)
            square = add("SquareNetDeviation", [batch], net)
            outputs[name] = add("MeanBatch", [], square)
            formulations[name] = "面积加权净偏差先求和再平方，再对样本取均值；不是逐点平方的平均。"
        else:
            adjacency = add("MatchFieldDeviceAndDtype", [width, width], "buffer_shapes.adjacency")
            weight = add("MatchFieldDeviceAndDtype", [width], "buffer_shapes.area_weights")
            transposed = add("TransposeAdjacency", [width, width], adjacency)
            neighborhood = add("MatmulNeighborhoodMean", [batch, width], "input_shapes.field", side={"adjacency_transpose": transposed})
            lap = add("SubtractNeighborhoodMean", [batch, width], "input_shapes.field", side={"neighborhood_mean": neighborhood})
            square = add("SquareLaplacian", [batch, width], lap)
            weighted = add("MultiplyAreaWeights", [batch, width], square, side={"weights": weight})
            reduced = add("SumFieldAxis", [batch], weighted)
            outputs[name] = add("MeanBatch", [], reduced)
            formulations[name] = "field-field@adjacency.T的图拉普拉斯逐点平方，面积加权求和，再对样本取均值；不是完整动量方程。"
    ops.group = "fixed_weight_aggregation"
    refs = list(outputs.values())
    stacked = add("StackResidualScalars", [len(refs)], refs[0], side={str(i): ref for i, ref in enumerate(refs[1:], 1)})
    unweighted = add("SumResiduals", [], stacked)
    weighted = add("MultiplyFixedWeight", [], unweighted, side={"weight": "buffer_shapes.lambda_pde"})
    outputs.update(unweighted=unweighted, weighted=weighted)
    return dict(contract="fixed-field-residual-shapes-v1", mode="training_loss", input_shapes=inputs,
        buffer_shapes=buffers, layers=ops.layers, output_shapes={k: [] for k in outputs}, output_sources=outputs,
        residual_names=names, parameter_count=0, operators_verified=False, formulations=formulations,
        limitations=["只是原固定标量偏差场规则，非独立预测模型/任意PDE求解或真实物理适用性证明。",
            "buffer_shapes解释固定张量/权重尺寸，不声称它们是nn.Module注册buffer；lambda_pde是固定Python权重，无可学习参数。",
            "面积权重由原环带半径生成并归一化；邻接为原含自环/去重邻居的行归一化图，节点ring-major-sector-minor。",
            "本接口只列算子尺寸，不构造邻接/面积张量，也不计算或验证实际算子摘要；operators_verified=false。",
            "momentum_smoothness与momentum_conservation映射同一残差名，不允许作为两项重复相加。",
            "先逐样本空间规约再批均值，最后各规则标量求和并乘固定lambda_pde，不是规则平均或平方之和替代净偏差平方。",
            "调用方另与同次预测的监督损失组合；本报告不猜监督损失定义，不把训练约束接入推理输出。",
            "候选FixedFieldPhysics.loss另要求float32、有限值及批量1～1024；普通ConstraintBundle没有相同批量上限，Shape不新增候选准入。"])
