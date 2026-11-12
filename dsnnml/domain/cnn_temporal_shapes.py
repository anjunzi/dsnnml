"""Declared frozen CNN backbone -> actual last-step LSTM, no source reads."""

import copy
import math

from dsnnml.domain.cnn_features import cnn_feature_contract
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.domain.cnn_temporal import MAX_BYTES, MAX_FRAMES
from dsnnml.domain.cnn_temporal_graph import validate_cnn_temporal_graph
from dsnnml.domain.model_shapes import _cnn, _empty_report, infer_bound_lstm_shapes
from dsnnml.domain.shape_operations import FunctionalShapes, ShapeError, dimension


def _features(parameters, frames):
    # Reuse the actual CNN structure walker, stopping before its unused head.
    cnn = _cnn(parameters, {"batch": "B"}, features_only=True)
    spatial = list(spatial_shape(parameters))
    channels = len(parameters["input_variables"])
    flat = channels * math.prod(spatial)
    inputs = {"grids": [frames, flat]}
    buffers = {key: [1, channels, *([1] * len(spatial))] for key in ("input_mean", "input_scale")}
    ops = FunctionalShapes(inputs, buffers, {"grids": "float32"}, {k: "float32" for k in buffers}, "encoder.forward")
    ref = ops.add("ReshapePhysicalFrames", [frames, channels, *spatial], "input_shapes.grids",
                  dtype="float32", field="source_models.structure")
    ref = ops.add("SubtractInputMean", [frames, channels, *spatial], ref, dtype="float32",
                  field="encoder.input_mean", side={"mean": "buffer_shapes.input_mean"})
    ops.add("DivideInputScale", [frames, channels, *spatial], ref, dtype="float32",
            field="encoder.input_scale", side={"scale": "buffer_shapes.input_scale"})
    for layer in cnn["layers"]:
        layer = copy.deepcopy(layer)
        for key in ("input_shape", "output_shape"):
            layer[key] = [frames if v == "B" else v for v in layer[key]]
        layer.update(index=len(ops.layers), input_source=f"layers[{len(ops.layers)-1}].output_shape",
                     shape_status="symbolic" if isinstance(frames, str) else "exact")
        ops.layers.append(layer)
    width = cnn["output_shapes"]["features"][-1]
    result = _empty_report("FrozenCNNFeatures", "forward")
    result.update(valid=True, shape_status="symbolic" if isinstance(frames, str) else "exact",
        input_shapes=inputs, output_shapes={"features": [frames, width]}, layers=ops.layers,
        parameter_count=cnn["parameter_count"], definition_sha256=cnn["definition_sha256"],
        buffer_shapes=buffers, buffer_dtypes={k: "float32" for k in buffers},
        symbols={frames: "B乘以固定历史步数；不是数据总帧数N。"} if isinstance(frames, str) else {},
        limitations=["只持有冻结conv/pool；不复制来源head，不做旧目标反归一化。",
            "本报告参数数是冻结骨干持有参数，组合可训练参数数只含LSTM。",
            "冻结CNN始终eval/no_grad，BN统计不更新；BN内部运行统计仍由来源制品核验，本报告仅列物理归一化buffer。",
            "均值/尺度从真实来源加载；此接口只说明尺寸，未读权重、统计或来源文件。"])
    return result


def infer_cnn_temporal_graph(graph, dimensions, declared, mode, sources):
    if mode not in {"inference", "forward"}:
        raise ShapeError("冻结CNN组合仅无状态forward，不支持step或递归状态。", "mode")
    if not isinstance(dimensions, dict) or set(dimensions) - {"batch"}:
        raise ShapeError("冻结CNN组合task_dimensions仅接受batch。", "task_dimensions")
    batch = dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    original = next(n for n in graph.nodes if n.component == "CNNFieldEncoder")
    raw = validate_cnn_temporal_graph(graph.to_dict(), source_job_id=original.parameters["source_job_id"])
    cnn, lstm = raw["nodes"]
    key = cnn["node_id"]
    field = "source_models." + key
    if not isinstance(sources, dict) or set(sources) != {key}:
        raise ShapeError("须单独声明该CNN来源结构；Shape不根据任务ID读取文件或猜默认骨干。", "source_models", "SHAPE_SOURCE_REQUIRED")
    source = sources[key]
    if not isinstance(source, dict) or set(source) != {"source_job_id", "source_identity", "structure"}:
        raise ShapeError("来源声明只含source_job_id、source_identity和structure。", field)
    if (source["source_job_id"] != cnn["parameters"]["source_job_id"]
            or source["source_identity"] != cnn["parameters"]["expected_source_identity"]):
        raise ShapeError("来源声明须与图中固定任务/身份一致；一致仍不证明权重已核验。", field, "SHAPE_SOURCE_MISMATCH")
    params = source["structure"]
    if not isinstance(params, dict) or ("component_definition" not in params and not {"channels", "kernel_size"} <= set(params)):
        raise ShapeError("来源structure须为完整结构子集；预置来源必须显式channels/kernel_size，不能猜来源默认值。", field + ".structure")
    try:
        contract = cnn_feature_contract(params)
    except (ValueError, KeyError, TypeError) as exc:
        raise ShapeError("来源结构声明无效：" + str(exc), field + ".structure") from exc
    data = raw["metadata"]["cnn_temporal_data"]
    spatial = list(spatial_shape(data))
    channels, targets, length = len(data["input_variables"]), len(data["target_variables"]), data["sequence_length"]
    if params["input_variables"] != data["input_variables"] or list(spatial_shape(params)) != spatial:
        raise ShapeError("来源有序输入变量和逐帧空间轴须与时序配方一致。", field + ".structure", "SHAPE_PORT_MISMATCH")
    if targets > 1024:
        raise ShapeError("原组合目标宽度最多1024。", "graph.metadata.cnn_temporal_data.target_variables")
    flat, width = channels * math.prod(spatial), contract["output_shape"][-1]
    base = key + ".training_data."
    expected = {"grids": ["N", channels, *spatial], "targets": ["N", targets],
                "times": ["N"], "trajectory_ids": ["N"], "split": ["N"]}
    if not isinstance(declared, dict) or set(declared) - {base + k for k in expected}:
        raise ShapeError("input_shapes只声明NPZ内grids/targets/times/trajectory_ids/split尺寸。", "input_shapes")
    shapes, rows = {}, set()
    for name, shape in expected.items():
        value = declared.get(base + name, shape)
        if (not isinstance(value, list) or len(value) != len(shape)
                or any(type(v) is not int or v != e for v, e in zip(value[1:], shape[1:]))):
            raise ShapeError("数组轴须与原变量/逐帧空间一致，不含历史窗口轴。", "input_shapes." + base + name, "SHAPE_PORT_MISMATCH")
        count = dimension(value[0], "N", "input_shapes." + base + name + "[0]", minimum=3 * (length + 1))
        if type(count) is int:
            if count > MAX_FRAMES:
                raise ShapeError("原数据合同最多100000帧。", "input_shapes." + base + name)
            rows.add(count)
        shapes[base + name] = list(value)
    if len(rows) > 1:
        raise ShapeError("五数组帧数必须一致。", "input_shapes", "SHAPE_PORT_MISMATCH")
    count = next(iter(rows)) if rows else "N"
    for shape in shapes.values():
        shape[0] = count
    if (3 * (length + 1) if count == "N" else count) * (4 * (flat + targets + 1) + 9) > MAX_BYTES:
        raise ShapeError("按最小浮点字节计算已超过原64MiB数据预算。", "input_shapes", "SHAPE_ELEMENT_BUDGET")
    frames = batch * length if type(batch) is int else ("B" if length == 1 else f"B*{length}")
    try:
        encoder = _features(params, frames)
    except ShapeError as exc:
        location = field + ".structure" + exc.field[len("parameters"):] if exc.field.startswith("parameters") else exc.field
        raise ShapeError(str(exc), location, exc.code) from exc
    try:
        network = infer_bound_lstm_shapes({k: v for k, v in lstm["parameters"].items()
                                          if k in {"hidden_dims", "dropout", "component_definition"}},
                                         dict(batch=batch, sequence_length=length), width, targets)
    except ShapeError as exc:
        index = next(i for i, node in enumerate(graph.nodes) if node.node_id == lstm["node_id"])
        location = f"graph.nodes[{index}]." + exc.field if exc.field.startswith("parameters") else exc.field
        raise ShapeError(str(exc), location, exc.code) from exc
    trainable, frozen = network["parameter_count"], encoder["parameter_count"]
    def port(transport, shape, role, description):
        return dict(transport=transport, tensor_shape=shape, role=role, description_zh=description)
    def adapter(path, operation, incoming, outgoing, description):
        return dict(call_path=path, operation=operation, input_shape=incoming, output_shape=outgoing,
                    parameter_count=0, description_zh=description)
    symbols = {"B": "完整历史调用批量，不是逐帧CNN批量或数据N。"} if batch == "B" else {}
    if count == "N":
        symbols["N"] = "五数组共同帧数；不知道轨迹/切分块，不推测窗口数。"
    if isinstance(frames, str) and frames != "B":
        symbols[frames] = "B乘以原sequence_length的逐帧调用量，不是字符串执行表达式。"
    return dict(mode="forward", input_shapes={"grid_history": [batch, length * flat]},
        output_shapes={"next_targets": [batch, targets]}, data_shapes=shapes,
        nodes=[dict(node_id=key, component="CNNFieldEncoder", call=encoder,
            input_ports={"training_data": port("dataset_artifact", [], "training_data", "五数组NPZ容器，见data_shapes；CNN只编码grids。")},
            output_ports={"features": port("cnn_feature_artifact", [frames, width], "inference_intermediate", "冻结池化特征，无物理单位；原阶段制品并非旧CNN回归预测。")}, shape_ignored_parameters=[]),
            dict(node_id=lstm["node_id"], component="LSTMBlackbox", call=network,
            input_ports={"features": port("cnn_feature_artifact", [batch, length, width], "inference_intermediate", "恢复窗口维，detach后送入LSTM；非POD系数。")},
            output_ports={"predictions": port("model_artifact", [batch, targets], "inference_output", "只取LSTM最后时刻，下一时刻物理目标，不是序列。")},
            shape_ignored_parameters=sorted(set(lstm["parameters"]) - {"hidden_dims", "dropout", "component_definition"}))],
        edges=[dict(**raw["edges"][0], source_shape=[frames, width], target_shape=[batch, length, width],
            role="inference_dataflow", transport="cnn_feature_artifact", adapter="RestoreFeatureSequence",
            description_zh="原阶段输送冻结特征制品；调用时reshape恢复B,T,F，真实适配见adapters，不自动插入新节点。")],
        adapters=[adapter("forward", "FlattenHistoryFrames", [batch, length * flat], [frames, flat], "完整历史拆为逐帧行。"),
            adapter("forward", "RestoreFeatureSequence", [frames, width], [batch, length, width], "逐帧冻结特征恢复为历史序列。"),
            adapter("forward_features", "DetachFeatures", [batch, length, width], [batch, length, width], "真实detach，梯度不流向CNN或外部特征输入。"),
            adapter("forward_features", "SelectLastTimeStep", [batch, length, targets], [batch, targets], "真实[:, -1, :]，不返回h/c或完整预测序列。")],
        parameter_count=trainable, parameter_counts=dict(trainable=trainable, frozen=frozen, total=trainable + frozen),
        source_bindings={key: dict(source_job_id=source["source_job_id"], source_identity=source["source_identity"], weights_verified=False)},
        symbols=symbols, data_dependencies={}, shape_status="symbolic" if symbols else "exact",
        split_sizes={}, window_counts={}, basis_links=[], constraints=[],
        limitations=["来源结构只是与图中固定ID/摘要一致的声明，未读取任务/模型文件，weights_verified始终false；不能授权生产。",
            "CNN只复制conv/pool且始终eval/no_grad；旧回归head及旧输出反归一化不参与，CNN权重与BN统计冻结。",
            "可训练参数只含LSTM；parameter_counts另列冻结骨干与持有总数，局部CNN call参数数是冻结参数。",
            "LSTM输入特征使用默认0/1统计；输出目标统计只拟合训练窗口实际标签，固定尺度保留，不来自旧CNN目标。",
            "输入历史按时间/C/空间C顺序展平，时间不是Conv1d/3d的空间轴；最后输出[B,K]。",
            "仅数组尺寸不能推断trajectory_ids/split内容，所以即使N已知也不填分区/窗口数；真实窗口不得跨轨迹或切分。",
            "无状态观察历史预测一采样间隔，不支持step/h/c递归或证明多步稳定。",
            "保留原两节点CPU合同，LSTM只支持1～4层每层≤512，不开放保存自定义LSTM、任意DAG或新训练模式。",
            "实际来源/归一化/样本独立性/运行预算和文件须生产预检及执行重验；不构造模型、不探测设备或创建Run。"])
