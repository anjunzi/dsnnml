"""Standalone LSTM sequence plus the actual shared training constraint bundle."""

from dsnnml.domain.blackbox_constraint_shapes import blackbox_constraint_shapes
from dsnnml.domain.blackbox_rules import blackbox_graph_rule_spec
from dsnnml.domain.component_registry import component_catalog
from dsnnml.domain.lstm_incremental import lstm_candidate_node
from dsnnml.domain.model_graph import ComponentKind
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.shape_operations import ShapeError, dimension


def infer_blackbox_graph(graph, dimensions, declared, mode):
    if mode not in {"inference", "forward"}:
        raise ShapeError("黑匣训练图只解释序列forward；有状态step请用已有单模型Shape接口。", "mode")
    if not isinstance(dimensions, dict) or set(dimensions) - {"batch"}:
        raise ShapeError("黑匣图task_dimensions仅接收逻辑调用batch。", "task_dimensions")
    if not isinstance(declared, dict):
        raise ShapeError("input_shapes须为Parquet逻辑列投影尺寸对象。", "input_shapes")
    network = next(node for node in graph.nodes if node.component == "LSTMBlackbox")
    if (graph.edges or graph.output_node != network.node_id or not network.trainable
            or network.kind is not ComponentKind.NEURAL_NETWORK
            or network.output_ports != ("predictions",)):
        raise ShapeError("黑匣Shape须为独立LSTM及无连线训练约束，不擅自串接其他输出包装。", "graph", "SHAPE_GRAPH_UNSUPPORTED")
    constraints = [node for node in graph.nodes if node is not network]
    if any(node.kind is not ComponentKind.PHYSICS_CONSTRAINT or node.trainable
           or node.input_ports or node.output_ports for node in constraints):
        raise ShapeError("训练约束须为无张量端口的非训练节点。", "graph.nodes")
    params = network.parameters
    strict = any(key in params for key in ("incremental", "component_definition"))
    if strict or params.get("checkpoint_interval_batches", 0):
        lstm_candidate_node(graph)
    field = f"graph.nodes[{list(graph.nodes).index(network)}].parameters"
    structural = {"input_variables", "output_variables", "hidden_dims", "dropout", "seq_len", "component_definition"}
    known = next(item.parameter_types for item in component_catalog() if item.component == "LSTMBlackbox")
    known = set(known) | {"variable_mapping", "variable_units", "train_ratio", "val_ratio", "test_ratio", "step_ms",
                         "lr_scheduler", "optimizer", "early_stopping_patience", "early_stopping_min_delta",
                         "onnx_opset", "onnx_simplify"}
    if set(params) - known:
        raise ShapeError("未知黑匣字段不能静默当作训练参数忽略。", field + "." + sorted(set(params) - known)[0])
    architecture = {key: value for key, value in params.items() if key in structural}
    # The actual graph-native executor trims names and defaults to 200 steps.
    for key in ("input_variables", "output_variables"):
        architecture[key] = [value.strip() for value in params[key]]
    architecture.setdefault("seq_len", 200)
    batch = dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    call = infer_model_shapes("LSTMBlackbox", architecture, dict(batch=batch), mode="forward")
    if not call["valid"]:
        error = call["error_items"][0]
        location = error["field"]
        if location.startswith("parameters"):
            location = field + location[len("parameters"):]
        raise ShapeError(error["description_zh"], location, error["code"])
    incoming, prediction = call["input_shapes"]["input"], call["output_shapes"]["predictions"]
    prefix = network.node_id + ".training_data."
    widths = {prefix + "input_variables": incoming[-1], prefix + "output_variables": prediction[-1]}
    if set(declared) - set(widths):
        raise ShapeError("黑匣数据只声明training_data.input_variables/output_variables有序列投影尺寸。", "input_shapes")
    data = {}
    for key, width in widths.items():
        shape = declared.get(key, ["N", width])
        if not isinstance(shape, list) or len(shape) != 2 or type(shape[1]) is not int or shape[1] != width:
            raise ShapeError("列投影须为[N,变量数]，不是已切窗口或批量。", "input_shapes." + key)
        data[key] = [dimension(shape[0], "N", "input_shapes." + key + "[0]"), width]
    rows = {value[0] for value in data.values() if isinstance(value[0], int)}
    if len(rows) > 1:
        raise ShapeError("输入/输出列来自同一Parquet，声明行数须相等。", "input_shapes")
    if rows:
        for shape in data.values():
            shape[0] = next(iter(rows))
    groups = []
    if constraints:
        spec = blackbox_graph_rule_spec(graph, network.node_id)
        source_field = f"graph.nodes[{list(graph.nodes).index(constraints[0])}].parameters"
        calculation = blackbox_constraint_shapes(spec["equations"], architecture["input_variables"], architecture["output_variables"],
            batch=batch, sequence_length=incoming[1], weight=spec["lambda_pde"], strict=strict, source_field=source_field)
        groups.append(dict(node_id=constraints[0].node_id, source_node_ids=[node.node_id for node in constraints],
            target_node=network.node_id, component="PINNConstraint", input_shape=prediction, output_shape=[],
            parameter_count=0, equations=spec["equations"], weight=spec["lambda_pde"], calculation=calculation,
            description_zh="所有列出的原约束节点合并为一个真实bundle，去重后只乘一次固定权重；零权或未解析规则不进入训练，见penalty_enabled/warnings。"))
    symbols = dict(call["symbols"])
    if not rows:
        symbols["N"] = "同一Parquet列投影的行数，未读取轨迹、时间和窗口；不猜切分/窗口数。"
    return dict(mode="forward", input_shapes={"inputs": incoming}, output_shapes={"predictions": prediction},
        data_shapes=data, parameter_count=call["parameter_count"], constraints=groups, shape_status="symbolic" if symbols else "exact",
        nodes=[dict(node_id=network.node_id, component="LSTMBlackbox", call=call,
            input_ports={"training_data": dict(transport="dataset_artifact", tensor_shape=[], role="training_data",
                description_zh="Parquet/目录制品；data_shapes为有序变量的列投影，不声称文件持有inputs/outputs数组或已切窗口。")},
            output_ports={"predictions": dict(transport="model_artifact", tensor_shape=prediction, role="inference_output",
                description_zh="序列forward真实返回完整[B,T,K]；交付step另有显式状态合同，不在这里取末步。")},
            shape_ignored_parameters=sorted(set(params) - structural))], symbols=symbols,
        limitations=["仅独立LSTM及实际训练规则；并非任意DAG或独立PINN.forward。",
            "默认序列长度取原图执行器200；batch是调用声明，不是训练batch_size。只读声明不证明数据或来源。",
            "约束模式由原图incremental/component_definition存在性决定，不能由前端另选宽松规则绕过候选合同。",
            "普通多个约束节点按原顺序合并/去重、共享同一权重，source_node_ids列出全部来源，不重复计算损失。",
            "普通节点weight_strategy等额外物理参数未进入原黑匣工厂；实际始终固定lambda，不宣称动态权重生效。",
            "N只用于核对同表行数；未读轨迹、时间、采样和切分，不估算样本窗数或保证最小训练数据量。",
            "训练预算/attention_heads等shape_ignored_parameters不参与层结构；不代表这些参数已通过生产校验。",
            "每个call/calculation内部引用局部有效，诊断与训练损失不同，不把constraints纳入推理输出。",
            "保留原数据/来源/设备/生产预检及执行复验；此报告不构造模型或写订单。"])
