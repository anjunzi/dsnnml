"""Actual fixed FieldSurrogate calls, separate from editable graph nodes."""

from dsnnml.domain.component_registry import component_catalog
from dsnnml.domain.field_geometry import MAX_FIELD_BYTES, field_sequence_plans
from dsnnml.domain.model_shapes import infer_bound_lstm_shapes, infer_model_shapes
from dsnnml.domain.shape_operations import ShapeError, dimension


def infer_field_template(graph, dimensions, declared, mode):
    node = graph.nodes[0]
    prefix = "graph.nodes[0].parameters"
    if (len(graph.nodes) != 1 or graph.training_mode.value != "staged" or graph.edges
            or graph.output_node != node.node_id or node.output_ports != ("dense_field",)):
        raise ShapeError("FieldSurrogate Shape沿用单节点staged、training_data→dense_field固定模板。", "graph", "SHAPE_GRAPH_UNSUPPORTED")
    if mode not in {"inference", "forward", "reconstruct", "reconstruct_channels", "step"}:
        raise ShapeError("FieldSurrogate支持forward/reconstruct/reconstruct_channels/step，默认inference解释reconstruct。", "mode")
    selected = "reconstruct" if mode == "inference" else mode
    if not isinstance(dimensions, dict) or set(dimensions) - {"batch", "pod_modes"}:
        raise ShapeError("固定模板仅接收batch/pod_modes，窗口来自seq_len。", "task_dimensions")
    batch = dimension(dimensions.get("batch", 1 if selected == "step" else "B"), "B", "task_dimensions.batch")
    if selected == "step" and batch != 1:
        raise ShapeError("现有FieldSurrogate.step使用batch=1显式状态。", "task_dimensions.batch")
    params = node.parameters
    known = next(c.parameter_types for c in component_catalog() if c.component == "FieldSurrogate")
    extras = set(params) - set(known) - {"fmu_step_ms"}
    if extras or "hpo" in params:
        key = sorted(extras)[0] if extras else "hpo"
        raise ShapeError("固定模板Shape不接收未知字段或HPO搜索空间。", prefix + "." + key)
    length = dimension(params.get("seq_len", 16), "T", prefix + ".seq_len")
    stride = dimension(params.get("stride", 1), "S", prefix + ".stride")
    if type(length) is not int or type(stride) is not int:
        raise ShapeError("seq_len和stride须为正整数，不能是符号。", prefix)
    names = ("conditions", "coarse_fields", "dense_fields", "coarse_coords", "dense_coords")
    base = node.node_id + ".training_data."
    if not isinstance(declared, dict) or set(declared) != {base + key for key in names}:
        raise ShapeError("请声明training_data五个真实数组的二维Shape；不读取文件猜测条件/网格/变量维数。", "input_shapes")
    data = {}
    for name in names:
        value, field = declared[base + name], "input_shapes." + base + name
        if not isinstance(value, list) or len(value) != 2:
            raise ShapeError("FieldSurrogate数组必须是二维，不能自行展平。", field)
        row = dimension(value[0], "N", field + "[0]", minimum=2 if name.endswith("coords") else 12)
        col = dimension(value[1], "D", field + "[1]")
        if type(col) is not int or (name.endswith("coords") and type(row) is not int):
            raise ShapeError("仅数据行数可保留N，条件/网格/变量维数须明确声明。", field)
        data[name] = [row, col]
    rows = {data[key][0] for key in names[:3] if type(data[key][0]) is int}
    if len(rows) > 1:
        raise ShapeError("conditions/coarse_fields/dense_fields必须时间对齐且行数相同。", "input_shapes", "SHAPE_PORT_MISMATCH")
    rows = next(iter(rows)) if rows else "N"
    for name in names[:3]:
        data[name][0] = rows
    source, coord = data["coarse_coords"]
    target, dense_coord = data["dense_coords"]
    coarse, dense, conditions = data["coarse_fields"][1], data["dense_fields"][1], data["conditions"][1]
    variables = coarse // source
    if (coord not in (2, 3) or coord != dense_coord or coarse % source or variables < 1
            or dense != target * variables):
        raise ShapeError("坐标须同为2D/3D；场列数须为节点数×相同变量数，node-major排列。", "input_shapes", "SHAPE_PORT_MISMATCH")
    plans, fit = [], {}
    if type(rows) is int:
        plans = field_sequence_plans(rows, length, stride)
        fit = dict(fit_samples=plans[0][2])
    # Check canonical float32 bytes; the actual archive may use float64 and needs its own check.
    minimum_rows = rows if type(rows) is int else 12
    elements = minimum_rows * (conditions + coarse + dense) + source * coord + target * coord
    if elements * 4 > MAX_FIELD_BYTES:
        raise ShapeError("声明数组超过既有64MiB规范化数据预算。", "input_shapes", "SHAPE_ELEMENT_BUDGET")

    def call(component, parameters, dims, call_mode):
        report = infer_model_shapes(component, parameters, dims, mode=call_mode)
        if not report["valid"]:
            error = report["error_items"][0]
            field = prefix + error["field"][len("parameters"):] if error["field"].startswith("parameters") else error["field"]
            raise ShapeError(error["description_zh"], field, error["code"])
        return report

    pod_params = {key: params[key] for key in ("n_modes", "energy_threshold") if key in params}
    pod_dims = dict(batch=batch, features=coarse, pod_modes=dimensions.get("pod_modes", "R"), **fit)
    if selected != "step":
        pod_dims["sequence_length"] = length
    encoded = call("PODReducer", pod_params, pod_dims, "encode")
    rank = encoded["output_shapes"]["coefficients"][-1]
    lstm_params = dict(hidden_dims=params.get("hidden_dims", [64, 32]), dropout=params.get("dropout", .1), seq_len=length)
    try:
        network = infer_bound_lstm_shapes(lstm_params, dict(batch=batch), conditions, rank,
                                         mode="step" if selected == "step" else "forward")
    except ShapeError as exc:
        field = prefix + exc.field[len("parameters"):] if exc.field.startswith("parameters") else exc.field
        raise ShapeError(str(exc), field, exc.code) from exc
    calls = {"lstm": network, "pod.encode_training_target": encoded}
    leading = [batch] if selected == "step" else [batch, length]
    adapters = []

    def adapt(path, operation, before, after, description):
        adapters.append(dict(call_path=path, operation=operation, input_shape=before, output_shape=after,
                             parameter_count=0, description_zh=description))

    final = leading + [rank]
    if selected != "forward":
        calls["pod.decode"] = call("PODReducer", pod_params, dict(pod_dims, pod_modes=rank), "decode")
        rbf_dims = dict(batch=batch, source_points=source, target_points=target, coordinate_dim=coord)
        if selected != "step":
            rbf_dims["sequence_length"] = length
        if fit:
            rbf_dims["fit_samples"] = fit["fit_samples"] * variables
        if variables > 1:
            rbf_dims["channels"] = variables
            adapt("_lift", "ReshapeNodeVariables", leading + [coarse], leading + [source, variables],
                  "实际coarse.reshape(...,S,V)，变量相邻；不是把S×V作为空间点。")
        calls["rbf"] = call("RBFLifter", {}, rbf_dims, "lift_channels" if variables > 1 else "lift")
        if variables > 1:
            adapt("_lift", "FlattenDenseVariables", leading + [target, variables], leading + [dense],
                  "实际升维后reshape(...,G×V)，不混合时间或批量轴。")
        final = leading + [dense]
        if selected == "reconstruct_channels":
            adapt("reconstruct_channels", "ReshapeDenseChannels", final, leading + [target, variables],
                  "reconstruct后显式还原G,V两轴，标量变量也保留末轴1。")
            final = leading + [target, variables]
    output_key = "coefficients" if selected == "forward" else "dense_field"
    outputs = {output_key: final}
    inputs = {"conditions": network["input_shapes"]["input"]}
    if selected == "step":
        inputs.update({k: v for k, v in network["input_shapes"].items() if k.startswith("state.")})
        outputs.update({k: v for k, v in network["output_shapes"].items() if k.startswith("state.")})
    dependencies = dict(encoded["data_dependencies"])
    symbols = dict(dependencies)
    if batch == "B":
        symbols["B"] = "调用批量，与拟合数据N及训练batch_size不同。"
    if rows == "N":
        symbols["N"] = "对齐数据行数；未知时不虚构分区、窗口数或拟合预算通过。"
    def port(shape, role, description):
        return dict(transport="dataset_artifact" if role == "training_data" else "model_artifact",
                    tensor_shape=shape, role=role, description_zh=description)
    return dict(mode=selected, input_shapes=inputs, output_shapes=outputs,
        data_shapes={base + k: v for k, v in data.items()}, parameter_count=network["parameter_count"],
        nodes=[dict(node_id=node.node_id, component=node.component, call=None, internal_calls=calls,
            input_ports={"training_data": port([], "training_data", "五数组NPZ容器，无单一张量形状；各数组见data_shapes。")},
            output_ports={"dense_field": port(leading + [dense], "inference_output", "原交付制品端口；forward仅返回系数，选择模式的真实返回以output_shapes为准。")},
            shape_ignored_parameters=sorted(set(params) - {"n_modes", "energy_threshold", "hidden_dims", "dropout", "seq_len", "stride"}))],
        adapters=adapters, edges=[], basis_links=[], constraints=[],
        split_sizes={p[0]: p[2] - p[1] for p in plans}, window_counts={p[0]: p[5] for p in plans},
        symbols=symbols, data_dependencies=dependencies,
        shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["原单节点FieldSurrogate是固定组合模板，内部调用不是新配方节点或可任意连线端口。",
            "forward仅输出系数序列；reconstruct输出稠密扁平场，reconstruct_channels保留G,V，step为batch=1显式h/c及空cache连续路径。",
            "pod.encode_training_target是独立监督来源，非条件输入的串行调用；其他内部调用按lstm→pod.decode→rbf执行，adapters标注实际插入位置。",
            "参数总数只计LSTM一次；同一POD encode/decode共享基底。R未知只校验参数下界，拟合后必须重验完整预算。",
            "生产默认hidden_dims=[64,32]、seq_len=16、dropout=0.1，不使用类构造器[256,128,64]/200替代。",
            "POD/RBF及归一化只使用训练行；多变量RBF拟合样本为N_train×V，不是N_train×S。dense_fields仅用于评估，不作为系数监督。",
            "固定70%/15%/剩余分区；同段条件和同时间系数窗口对应，不是同网格模型的下一时刻预测；不跨分区。",
            "不读取NPZ、不检查坐标/时间/来源/数值、父身份、训练参数或物理值导出；候选实际继承基底及归一化须另验。",
            "静态解释不构造模型、探测设备或创建订单；预算是现有规划/规范化数组限制，不是峰值内存、实时性或精度承诺。"])
