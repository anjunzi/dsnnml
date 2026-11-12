"""Fixed observed-history prediction, including the real joint residual branch."""

from dsnnml.domain.joint_temporal import validate_joint_allocation
from dsnnml.domain.model_shapes import _empty_report, infer_bound_lstm_shapes, infer_model_shapes
from dsnnml.domain.pod_identity import resolve_field_pod_parameters
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError, dimension
from dsnnml.domain.temporal_geometry import (
    MAX_TEMPORAL_BYTES,
    temporal_rank_bound,
    temporal_split_ranges,
    temporal_window_count,
)
from dsnnml.domain.temporal_incremental import temporal_candidate_nodes


def _residual(batch, rank, features, hidden):
    """Joint forward residual path; no invented standalone residual public API."""
    inputs = dict(coefficients=[batch, rank], base_field=[batch, features])
    buffers = {"network.output_mean": [rank], "network.output_std": [rank], "field_scale": [features]}
    ops = FunctionalShapes(inputs, buffers, {k: "float32" for k in inputs},
                           {k: "float32" for k in buffers}, "JointTemporalField.residual_path")
    field = "parameters.decoder_hidden"
    value = ops.add("SubtractCoefficientMean", [batch, rank], "input_shapes.coefficients", dtype="float32",
        field="model.network.output_mean", side={"mean": "buffer_shapes.network.output_mean"})
    value = ops.add("DivideCoefficientScale", [batch, rank], value, dtype="float32",
        field="model.network.output_std", side={"scale": "buffer_shapes.network.output_std"})
    counts = [None if rank == "R" else (rank + 1) * hidden, 0, (hidden + 1) * features]
    for i, operation, width in ((0, "Linear", hidden), (1, "Tanh", hidden), (2, "Linear", features)):
        value = ops.add(operation, [batch, width], value, dtype="float32", field=field)
        layer = ops.layers[-1]
        layer.update(operation_kind="module", module_path="residual_decoder." + str(i), parameter_count=counts[i])
        if operation == "Linear":
            incoming = rank if i == 0 else hidden
            layer["parameter_shapes"] = {f"residual_decoder.{i}.weight": [width, incoming], f"residual_decoder.{i}.bias": [width]}
    value = ops.add("ScaleFieldResidual", [batch, features], value, dtype="float32",
        field="model.field_scale", side={"scale": "buffer_shapes.field_scale"})
    ops.add("AddPODBaseField", [batch, features], value, dtype="float32", field="model.pod",
            side={"base_field": "input_shapes.base_field"})
    result = _empty_report("JointTemporalField.residual_path", "forward")
    dependent = {"R": "共享POD实际秩影响残差首层参数，拟合后重验。"} if rank == "R" else {}
    symbols = dict(dependent)
    if batch == "B":
        symbols["B"] = "一次历史窗口调用批量。"
    result.update(valid=True, input_shapes=inputs, output_shapes={"next_field": [batch, features]},
        buffer_shapes=buffers, buffer_dtypes={k: "float32" for k in buffers}, layers=ops.layers,
        parameter_count=None if rank == "R" else sum(counts), symbols=symbols, data_dependencies=dependent,
        shape_status="data_dependent" if dependent else "symbolic" if symbols else "exact",
        limitations=["这是Joint.forward内真实残差分支说明，不是单独公开组件或可编辑配方节点。",
            "先将已反归一化的预测系数重新归一化，再Linear/Tanh/Linear，乘field_scale后与同一POD基底场相加。",
            "末层初始化为零不代表没有参数或始终无作用；联合训练同时更新LSTM和残差头，POD保持固定。"])
    return result


def infer_temporal_graph(graph, dimensions, declared, mode, *, joint=False):
    if mode not in {"inference", "forward"}:
        raise ShapeError("同网格/Joint图只解释无状态forward，不是FieldSurrogate的有状态step。", "mode")
    if not isinstance(dimensions, dict) or set(dimensions) - {"batch", "pod_modes"}:
        raise ShapeError("仅声明batch和pod_modes，窗口/轴来自原配方。", "task_dimensions")
    batch = dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    if joint:
        network = graph.nodes[0]
        pod = decoder = network
        data = network.parameters
        pod_params = {k: data[k] for k in ("n_modes", "energy_threshold") if k in data}
        base = network.node_id + ".training_data."
    else:
        pod, network, decoder = temporal_candidate_nodes(graph)
        data = graph.metadata["temporal_data"]
        pod_params = pod.parameters
        base = pod.node_id + ".snapshots."
    indices = {n.node_id: i for i, n in enumerate(graph.nodes)}
    def field(node):
        return f"graph.nodes[{indices[node.node_id]}].parameters"
    points, variables = len(data["point_ids"]), len(data["field_variables"])
    features, length, stride = points * variables, data["sequence_length"], data.get("stride", 1)
    dimension(length, "T", "parameters.sequence_length" if joint else "graph.metadata.temporal_data.sequence_length")
    keys = {base + "times": ["N"], base + "snapshots": ["N", points, variables]}
    if not isinstance(declared, dict) or set(declared) - set(keys):
        raise ShapeError("input_shapes只接收数据端口内times[N]与snapshots[N,P,V]。", "input_shapes")
    shapes, rows = {}, set()
    for key, expected in keys.items():
        value = declared.get(key, expected)
        if (not isinstance(value, list) or len(value) != len(expected)
                or any(type(v) is not int or v != e for v, e in zip(value[1:], expected[1:]))):
            raise ShapeError("times为一维，snapshots为[N,点数,变量数]，不得自行展平或改变顺序。", "input_shapes." + key, "SHAPE_PORT_MISMATCH")
        count = dimension(value[0], "N", "input_shapes." + key + "[0]", minimum=3)
        if type(count) is int:
            rows.add(count)
        shapes[key] = list(value)
    if len(rows) > 1:
        raise ShapeError("时间与快照的声明行数不一致。", "input_shapes", "SHAPE_PORT_MISMATCH")
    rows = next(iter(rows)) if rows else "N"
    for value in shapes.values():
        value[0] = rows
    if (rows if type(rows) is int else 3) * (features + 1) * 4 > MAX_TEMPORAL_BYTES:
        raise ShapeError("即使按float32最小字节计算也超过原64MiB数据预算。", "input_shapes", "SHAPE_ELEMENT_BUDGET")
    splits, windows, fit = {}, {}, {}
    if type(rows) is int:
        try:
            for name, start, stop in temporal_split_ranges(rows, data.get("train_fraction", .7), data.get("validation_fraction", .15)):
                splits[name] = stop - start
                windows[name] = temporal_window_count(start, stop, length, stride)
        except ValueError as exc:
            raise ShapeError("既有时序分区无法构造完整历史及下一步目标：" + str(exc), "input_shapes") from exc
        fit = dict(fit_samples=splits["train"])
    def call(component, params, dims, call_mode, owner):
        report = infer_model_shapes(component, params, dims, mode=call_mode)
        if not report["valid"]:
            error = report["error_items"][0]
            location = field(owner) + error["field"][len("parameters"):] if error["field"].startswith("parameters") else error["field"]
            raise ShapeError(error["description_zh"], location, error["code"])
        return report
    common = dict(batch=batch, features=features, pod_modes=dimensions.get("pod_modes", "R"), **fit)
    encoded = call("PODReducer", pod_params, dict(common, sequence_length=length), "encode", pod)
    rank = encoded["output_shapes"]["coefficients"][-1]
    configured = resolve_field_pod_parameters(pod_params).get("n_modes")
    if configured is not None and splits and configured > temporal_rank_bound(splits["train"], features):
        suffix = ".component_definition.configuration.n_modes" if "component_definition" in pod_params else ".n_modes"
        raise ShapeError("固定n_modes超过中心化训练行数减1/场维上限。", field(pod) + suffix)
    network_params = network.parameters
    structural = {"component_definition": network_params["component_definition"]} if "component_definition" in network_params else {
        "hidden_dims": network_params.get("hidden_dims", [16]), "dropout": network_params.get("dropout", 0.)}
    try:
        lstm = infer_bound_lstm_shapes(dict(structural, seq_len=length), dict(batch=batch), rank, rank)
    except ShapeError as exc:
        location = field(network) + exc.field[len("parameters"):] if exc.field.startswith("parameters") else exc.field
        raise ShapeError(str(exc), location, exc.code) from exc
    decoded = call("PODReducer" if joint else "PODDecoder", pod_params if joint else {}, dict(common, pod_modes=rank), "decode", decoder)
    adapters = [dict(call_path="forward", operation="ReshapePhysicalHistory", input_shape=[batch, length * features],
        output_shape=[batch, length, features], parameter_count=0, description_zh="真实histories.reshape(-1,T,D)，时间/测点/变量C顺序，非可编辑连线。"),
        dict(call_path="predict_coefficients", operation="SelectLastTimeStep", input_shape=[batch, length, rank],
        output_shape=[batch, rank], parameter_count=0, description_zh="真实network(histories)[:, -1, :]，仅最后时刻系数用于下一场解码；h/c不返回。")]
    def port(transport, shape, role, description):
        return dict(transport=transport, tensor_shape=shape, role=role, description_zh=description)
    count = lstm["parameter_count"]
    edges, basis = [], []
    if joint:
        hidden = network_params.get("decoder_hidden", 16)
        try:
            validate_joint_allocation(features, 1 if rank == "R" else rank, hidden)
        except ValueError as exc:
            raise ShapeError("超过原Joint解码分配预算：" + str(exc), field(network), "SHAPE_ELEMENT_BUDGET") from exc
        residual = _residual(batch, rank, features, hidden)
        count = None if count is None else count + residual["parameter_count"]
        nodes = [dict(node_id=network.node_id, component=network.component, call=None,
            internal_calls={"pod.encode": encoded, "network": lstm, "pod.decode": decoded, "residual_path": residual},
            input_ports={"training_data": port("dataset_artifact", [], "training_data", "times/snapshots NPZ容器，数组见data_shapes，无单一张量尺寸。")},
            output_ports={"predictions": port("model_artifact", [batch, features], "inference_output", "下一时刻物理场=POD基底场+已缩放可学习残差，不输出整个序列。")},
            shape_ignored_parameters=sorted(set(network_params) & {"epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches"}))]
    else:
        nodes = [dict(node_id=pod.node_id, component=pod.component, call=encoded,
            input_ports={"snapshots": port("dataset_artifact", shapes[base + "snapshots"], "training_data", "NPZ含times和snapshots；POD只在训练行拟合，调用时编码物理历史。")},
            output_ports={"coefficients": port("pod_checkpoint", [batch, length, rank], "inference_intermediate", "真实端口为POD阶段制品；已编码历史送入LSTM，训练目标另取下一行同基底系数。")}, shape_ignored_parameters=[]),
            dict(node_id=network.node_id, component=network.component, call=lstm,
            input_ports={"coefficients": port("pod_checkpoint", [batch, length, rank], "inference_intermediate", "系数历史，经训练统计归一化；阶段制品携带基底而非直接张量。")},
            output_ports={"predicted_coefficients": port("temporal_checkpoint", [batch, rank], "inference_intermediate", "本阶段模型仅取内部LSTM序列最后时刻；见SelectLastTimeStep适配。")},
            shape_ignored_parameters=sorted(set(network_params) - set(structural))),
            dict(node_id=decoder.node_id, component=decoder.component, call=decoded,
            input_ports={"coefficients": port("temporal_checkpoint", [batch, rank], "inference_intermediate", "与编码相同POD基底，不能替换另一来源基底。")},
            output_ports={"reconstructed_field": port("model_artifact", [batch, features], "inference_output", "无状态预测下一场，交付模型输入为完整展平观测历史。")}, shape_ignored_parameters=[])]
        for edge in graph.edges:
            shape = [batch, length, rank] if edge.source_node == pod.node_id else [batch, rank]
            edges.append(dict(source_node=edge.source_node, source_port=edge.source_port, target_node=edge.target_node,
                target_port=edge.target_port, source_shape=shape, target_shape=shape, role="inference_dataflow", adapter=None,
                transport="pod_checkpoint" if edge.source_node == pod.node_id else "temporal_checkpoint",
                description_zh="原阶段边运输检查点；数值历史编码/最后时刻预测在模型调用时发生，不是文件内预存预测。"))
        basis = [dict(source_node=pod.node_id, target_node=n.node_id, basis_shape=[features, rank], mean_shape=[features],
            description_zh="固定同一训练POD基底/均值；尺寸一致不是身份/数据来源证明。") for n in (network, decoder)]
    dependencies = dict(encoded["data_dependencies"])
    symbols = dict(dependencies)
    if batch == "B":
        symbols["B"] = "一次完整历史调用的批量，不是N行或T长度。"
    if rows == "N":
        symbols["N"] = "原时间序列行数，未知时不伪造分区、窗口数或拟合秩上界。"
    return dict(mode="forward", input_shapes={"history": [batch, length * features]}, output_shapes={"next_field": [batch, features]},
        data_shapes=shapes, nodes=nodes, edges=edges, adapters=adapters, basis_links=basis, constraints=[],
        parameter_count=count, split_sizes=splits, window_counts=windows, symbols=symbols, data_dependencies=dependencies,
        shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["同一网格T步观测历史→下一步物理场；不是递归多步稳定性验收，不是FieldSurrogate同时间条件重建。",
            "输入按时间/点/变量C顺序展平，固定适配还原T,D；LSTM内部输出[B,T,R]，实际选择最后时刻后解码为[B,D]。",
            "使用原分区/窗口计数，历史和下一行目标不跨段；POD及归一化只用训练段，不读取数据核验等间隔时间/变量顺序。",
            "显式n_modes受min(N_train−1,D)限制；自动拟合实际R不猜数，具体制品和数值状态仍需执行校验。",
            "POD encode/decode共享同一固定基底；预置/合法派生POD与LSTM沿用原合同，不能任意替换端口。",
            "Joint残差头参数单独计入；末层零初始化也有参数。R未知只检查参数/分配下界，拟合后仍须完整重验。",
            "普通同网格归一化使用训练系数总体标准差，小尺度替换1；Joint系数及物理场尺度下限1e-6，不能互换。",
            "候选实际复用父基底/统计须另做身份检查；静态尺寸不会授权候选、恢复、导出或生产准入。",
            "无真实模型构造、文件读取、设备探测或订单/Run写入；静态声明不保证真实文件/内存/精度。"])
