"""Static explanations of actual fixed graph executors, never execution admission."""

import copy
import hashlib
import json
import math

from dsnnml.domain.component_registry import component_catalog
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.field_constraint_shapes import field_constraint_shapes
from dsnnml.domain.field_geometry import field_split_sizes
from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, gnn_defaults
from dsnnml.domain.gnn_incremental import field_candidate_nodes
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.shape_operations import ShapeError, dimension

CONTRACT = "graph-shapes-v1"


def _graph(raw):
    """Preserve the existing parser, but reject its coercions at this new seam."""
    if (not isinstance(raw, dict) or set(raw) - {"graph_id", "name", "schema_version", "nodes", "edges", "output_node", "training_mode", "metadata"}
            or raw.get("schema_version", "1.0") != "1.0"):
        raise ShapeError("图快照字段或版本不符合当前合同。", "graph")
    for key in ("graph_id", "name", "output_node"):
        if not isinstance(raw.get(key), str) or not raw[key].strip() or len(raw[key]) > 128:
            raise ShapeError("图标识/名称须为非空有界字符串。", "graph." + key)
    nodes, edges = raw.get("nodes"), raw.get("edges", [])
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 32 or not isinstance(edges, list) or len(edges) > 64:
        raise ShapeError("Shape图解释最多32节点/64条边；不代表任意DAG支持。", "graph.nodes")
    for i, node in enumerate(nodes):
        field = f"graph.nodes[{i}]"
        if not isinstance(node, dict) or set(node) - {"node_id", "component", "kind", "trainable", "parameters", "input_ports", "output_ports", "metadata"}:
            raise ShapeError("节点仅接收已有图合同字段。", field)
        for key in ("node_id", "component", "kind"):
            if not isinstance(node.get(key), str) or not node[key].strip() or len(node[key]) > 128:
                raise ShapeError("节点标识/组件/类型须为非空有界字符串。", field + "." + key)
        if type(node.get("trainable", False)) is not bool or not isinstance(node.get("parameters", {}), dict):
            raise ShapeError("trainable须为布尔值，parameters须为对象。", field)
        for key in ("input_ports", "output_ports"):
            ports = node.get(key, [])
            if (not isinstance(ports, list) or len(ports) > 32 or any(not isinstance(p, str) or not p or len(p) > 128 for p in ports)
                    or len(set(ports)) != len(ports)):
                raise ShapeError("端口须为有界且不重复的字符串列表。", field + "." + key)
        if not isinstance(node.get("metadata", {}), dict):
            raise ShapeError("节点metadata须为对象。", field + ".metadata")
    for i, edge in enumerate(edges):
        if (not isinstance(edge, dict) or set(edge) != {"source_node", "target_node", "source_port", "target_port"}
                or any(not isinstance(v, str) or not v or len(v) > 128 for v in edge.values())):
            raise ShapeError("边须显式指定两端节点及端口。", f"graph.edges[{i}]")
    if not isinstance(raw.get("metadata", {}), dict):
        raise ShapeError("图metadata须为对象。", "graph.metadata")
    try:
        graph = ModelGraph.from_dict(raw)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    except (ValueError, KeyError, TypeError) as exc:
        raise ShapeError("图不符合既有执行合同：" + str(exc), "graph", "SHAPE_GRAPH_INVALID") from exc
    return graph, profile


def infer_graph_shapes(raw, task_dimensions=None, input_shapes=None, *, mode="inference", source_models=None):
    result = dict(schema_version="1.0", contract=CONTRACT, graph_id=None, execution_shape=None,
        valid=False, shape_status="unresolved", side_effects=False, dispatch_authorized=False,
        input_shapes={}, output_shapes={}, data_shapes={}, nodes=[], edges=[], basis_links=[], constraints=[],
        parameter_count=None, symbols={}, data_dependencies={}, split_sizes={}, request_sha256=None,
        error_items=[], limitations=[], mode=mode, adapters=[], window_counts={})
    try:
        payload = copy.deepcopy(dict(graph=raw, mode=mode, task_dimensions={} if task_dimensions is None else task_dimensions,
                                     input_shapes={} if input_shapes is None else input_shapes))
        if source_models is not None:
            payload["source_models"] = copy.deepcopy(source_models)
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > 262144:
            raise ShapeError("图Shape请求超过256KiB静态规划预算。", "graph", "SHAPE_ELEMENT_BUDGET")
        graph, profile = _graph(payload["graph"])
        result.update(graph_id=graph.graph_id, execution_shape=profile.shape.value)
        components = {node.component for node in graph.nodes}
        sources = payload.get("source_models", {})
        if components != {"CNNFieldEncoder", "LSTMBlackbox"} and sources:
            raise ShapeError("source_models仅用于固定冻结CNN→LSTM来源声明。", "source_models")
        if components == {"CNNFieldEncoder", "LSTMBlackbox"}:
            from dsnnml.domain.cnn_temporal_shapes import infer_cnn_temporal_graph

            result.update(infer_cnn_temporal_graph(graph, payload["task_dimensions"], payload["input_shapes"], mode, sources))
        elif components in ({"LSTMBlackbox"}, {"LSTMBlackbox", "PINNConstraint"}):
            from dsnnml.domain.blackbox_graph_shapes import infer_blackbox_graph

            result.update(infer_blackbox_graph(graph, payload["task_dimensions"], payload["input_shapes"], mode))
        elif components == {"FieldSurrogate"}:
            from dsnnml.domain.field_template_shapes import infer_field_template

            result.update(infer_field_template(graph, payload["task_dimensions"], payload["input_shapes"], mode))
        elif components in ({"PODReducer", "LSTMBlackbox", "PODDecoder"}, {"JointTemporalField"}):
            from dsnnml.domain.temporal_shapes import infer_temporal_graph

            result.update(infer_temporal_graph(graph, payload["task_dimensions"], payload["input_shapes"], mode,
                                              joint=components == {"JointTemporalField"}))
        elif components - {"PODReducer", "GNNTopologyModel", "PODDecoder", "PINNConstraint"}:
            raise ShapeError("图Shape支持独立LSTM及训练约束、固定场图、FieldSurrogate、同网格/Joint及冻结CNN时序；其他图待接入，不影响原生产能力。", "graph.nodes", "SHAPE_GRAPH_UNSUPPORTED")
        else:
            if mode != "inference":
                raise ShapeError("显式POD/GNN/Decoder固定图仅支持inference模式。", "mode")
            result.update(_field(graph, payload["task_dimensions"], payload["input_shapes"]))
        result.update(valid=True, request_sha256=hashlib.sha256(encoded).hexdigest())
    except ShapeError as exc:
        result["error_items"] = [dict(code=exc.code, description_zh=str(exc), field=exc.field)]
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
        result["error_items"] = [dict(code="SHAPE_GRAPH_INVALID", description_zh="图Shape输入不符合固定合同：" + str(exc), field="graph")]
    return result


def _field(graph, dimensions, declared):
    try:
        pod, network, decoder = field_candidate_nodes(graph)
    except ValueError as exc:
        raise ShapeError("固定场图连接/角色不匹配：" + str(exc), "graph", "SHAPE_GRAPH_UNSUPPORTED") from exc
    indices = {node.node_id: i for i, node in enumerate(graph.nodes)}
    def node_field(node, suffix="parameters"):
        return f"graph.nodes[{indices[node.node_id]}]." + suffix
    if not isinstance(dimensions, dict) or set(dimensions) - {"batch", "pod_modes"}:
        raise ShapeError("本固定图task_dimensions仅接收batch及pod_modes声明。", "task_dimensions")
    batch = dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    if not isinstance(declared, dict):
        raise ShapeError("input_shapes须按外部端口键传二维尺寸对象。", "input_shapes")
    gnn_fields = {"condition_variables", "field_variables", "n_rings", "n_sectors", "n_vars", "component_definition", *STRUCTURAL_FIELDS}
    known = next(c.parameter_types for c in component_catalog() if c.component == "GNNTopologyModel")
    extra = set(network.parameters) - set(known) - gnn_fields - {"fmu_step_ms"}
    if extra:
        raise ShapeError("未知GNN字段不能作为可忽略训练参数：" + sorted(extra)[0], node_field(network) + "." + sorted(extra)[0])
    if decoder.parameters:
        raise ShapeError("固定Decoder必须沿用POD的同一基底，parameters须为空。", node_field(decoder))
    def call(node, params, dims, mode):
        report = infer_model_shapes(node.component, params, dims, mode=mode)
        if not report["valid"]:
            error = report["error_items"][0]
            field = error["field"]
            if field.startswith("parameters"):
                field = node_field(node) + field[len("parameters"):]
            elif node.component in {"PODReducer", "PODDecoder"} and field in {"task_dimensions", "task_dimensions.features", "task_dimensions.fit_samples"}:
                field = "input_shapes." + pod.node_id + ".snapshots"
                field += {"task_dimensions.features": "[1]", "task_dimensions.fit_samples": "[0]"}.get(error["field"], "")
            raise ShapeError(error["description_zh"], field, error["code"])
        return report
    gnn_params = {k: v for k, v in network.parameters.items() if k in gnn_fields}
    # Let the shared GNN kernel resolve topology/defaults before deriving D.
    gnn = call(network, gnn_params, dict(batch=batch, pod_modes=dimensions.get("pod_modes", "R")), "forward")
    field_dim = gnn["topology"]["field_dimension"]
    cond_dim = gnn["input_shapes"]["input"][-1]
    keys = {pod.node_id + ".snapshots": field_dim, network.node_id + ".conditions": cond_dim}
    if set(declared) - set(keys):
        raise ShapeError("input_shapes仅允许POD.snapshots和GNN.conditions两个实际外部端口。", "input_shapes")
    data = {}
    for key, width in keys.items():
        shape = declared.get(key, ["N", width])
        if not isinstance(shape, list) or len(shape) != 2:
            raise ShapeError("场数据端口须为[N,变量维数]，不自动展平。", "input_shapes." + key)
        rows = dimension(shape[0], "N", "input_shapes." + key + "[0]", minimum=4)
        if type(shape[1]) is not int or shape[1] != width:
            raise ShapeError("端口末轴与变量/拓扑不匹配，不自动广播或reshape。", "input_shapes." + key + "[1]", "SHAPE_PORT_MISMATCH")
        data[key] = [rows, width]
    known_rows = {shape[0] for shape in data.values() if type(shape[0]) is int}
    if len(known_rows) > 1:
        raise ShapeError("两外部端口必须引用同一NPZ的对齐行，声明行数不一致。", "input_shapes", "SHAPE_PORT_MISMATCH")
    rows = next(iter(known_rows)) if known_rows else "N"
    data = {k: [rows, v[1]] for k, v in data.items()}
    ratios = [network.parameters.get(k, v) for k, v in (("train_ratio", .7), ("val_ratio", .15), ("test_ratio", .15))]
    if (any(type(v) not in (int, float) or not 0 < v <= 1 or not math.isfinite(v) for v in ratios)
            or not math.isclose(sum(ratios), 1., rel_tol=0., abs_tol=1e-9)):
        raise ShapeError("训练/验证/留出比例须为有限正数且和为1，与现有场执行器一致。", node_field(network) + ".train_ratio")
    split = {}
    fit = {}
    if type(rows) is int:
        counts = field_split_sizes(rows, ratios[0], ratios[1])
        if counts[0] < 2 or min(counts[1:]) < 1:
            raise ShapeError("已有切分至少要求2训练、1验证、1留出样本。", "input_shapes")
        split = dict(zip(("train", "validation", "holdout"), counts))
        fit = dict(fit_samples=counts[0])
    pod_report = call(pod, pod.parameters, dict(batch=batch, features=field_dim, pod_modes=dimensions.get("pod_modes", "R"), **fit), "encode")
    rank = pod_report["output_shapes"]["coefficients"][-1]
    gnn = call(network, gnn_params, dict(batch=batch, pod_modes=rank), "forward")
    decoded = call(decoder, {}, dict(batch=batch, features=field_dim, pod_modes=rank, **fit), "decode")
    def port(transport, shape, role, description):
        return dict(transport=transport, tensor_shape=shape, role=role, description_zh=description)
    coeff, field = [batch, rank], [batch, field_dim]
    nodes = [dict(node_id=pod.node_id, component=pod.component, call=pod_report,
        input_ports={"snapshots": port("dataset_artifact", data[pod.node_id + ".snapshots"], "training_data", "同一NPZ中的fields，POD仅在训练切分拟合。")},
        output_ports={"coefficients": port("pod_checkpoint", coeff, "training_target", "端口实际为POD检查点；GNN阶段用其encode训练/验证场，非串行forward输入。")}, shape_ignored_parameters=[]),
        dict(node_id=network.node_id, component=network.component, call=gnn,
        input_ports={"conditions": port("dataset_artifact", data[network.node_id + ".conditions"], "training_data", "同一NPZ中的conditions；实际forward只接收条件批。"),
                     "coefficients": port("pod_checkpoint", coeff, "training_target", "由POD编码产生监督目标，不与conditions拼接。")},
        output_ports={"predicted_coefficients": port("gnn_checkpoint", coeff, "inference_intermediate", "阶段输出为GNN检查点；系数在forward时计算。")},
        shape_ignored_parameters=sorted(set(network.parameters) - gnn_fields - {"train_ratio", "val_ratio", "test_ratio"})),
        dict(node_id=decoder.node_id, component=decoder.component, call=decoded,
        input_ports={"coefficients": port("gnn_checkpoint", coeff, "inference_intermediate", "装载GNN/POD后计算预测系数；不是文件内预存的预测矩阵。")},
        output_ports={"reconstructed_field": port("model_artifact", field, "inference_output", "交付模型运行时输出全场；逻辑Decoder为同一POD.decode，不是新网络。")}, shape_ignored_parameters=[])]
    edges = []
    for edge in graph.edges:
        supervision = edge.source_node == pod.node_id
        edges.append(dict(source_node=edge.source_node, source_port=edge.source_port,
            target_node=edge.target_node, target_port=edge.target_port, source_shape=coeff, target_shape=coeff,
            role="training_supervision" if supervision else "inference_dataflow", adapter=None,
            transport="pod_checkpoint" if supervision else "gnn_checkpoint",
            description_zh="同一基底的监督目标来源，非GNN.forward输入。" if supervision else "预测系数到同基底解码；阶段运输的是模型制品。"))
    constraints = [dict(node_id=n.node_id, target_node=network.node_id, component="PINNConstraint",
        input_shape=field, output_shape=[], parameter_count=0,
        equations=list(n.parameters["equations"]), weight=n.parameters.get("lambda_pde", .1),
        calculation=field_constraint_shapes(n.parameters, batch=batch,
            n_rings=network.parameters.get("n_rings", gnn_defaults()["n_rings"]),
            n_sectors=network.parameters.get("n_sectors", gnn_defaults()["n_sectors"]), source_field=node_field(n)),
        description_zh="固定单变量场训练正则：对重建场计算标量损失，不是推理连线或独立forward；不验证PDE物理适用性。")
        for n in graph.nodes if n.component == "PINNConstraint"]
    dependencies = dict(pod_report["data_dependencies"])
    if rank == "R":
        upper = min(field_dim, 512, split.get("train", field_dim))
        dependencies["R"] = f"固定图共享同一POD实际阶数，1≤R≤{upper}；由训练切分拟合决定，阈值不等于固定秩。"
    symbols = dict(dependencies)
    if batch == "B":
        symbols["B"] = "一次模型调用或监督批的行数，不是完整数据N；普通训练实际全批，候选可分批。"
    if rows == "N":
        symbols["N"] = "同一NPZ对齐总行数；未知时不估算切分或POD拟合样本上界。"
    basis_links = [dict(source_node=pod.node_id, target_node=n.node_id, basis_shape=[field_dim, rank], mean_shape=[field_dim],
        description_zh="运行时复制/引用同一训练POD基底和均值，非额外可学习参数；Shape一致不证明制品身份。") for n in (network, decoder)]
    return dict(input_shapes={"conditions": [batch, cond_dim]}, output_shapes={"reconstructed_field": field},
        data_shapes=data, nodes=nodes, edges=edges, basis_links=basis_links, constraints=constraints,
        split_sizes=split, parameter_count=gnn["parameter_count"], symbols=symbols, data_dependencies=dependencies,
        shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["仅解释当前固定场图。图边是阶段制品传递；逻辑张量尺寸不表示文件直接存储该矩阵。",
                     "POD输出监督目标，GNN.forward只接收原始条件；预测系数用相同POD基底解码为node-major全场，无隐式归一化/reshape。",
                     "内部层引用以每个node.call报告为局部作用域；参数总数仅计GNN，POD基与均值不重复计数。",
                     "input_shapes为外部数据端口尺寸声明；两端口须实际引用同一NPZ，单边已知N只按此必要条件传播，不核实文件。",
                     "按真实train/val/test比例推导POD拟合样本数，不能使用全部N拟合；实际切分身份/无泄漏/基底摘要须执行重验。",
                     "shape_ignored_parameters只列不影响本报告尺寸的现有字段，不证明其值合法或训练可受理。",
                     "可附单个既有固定正权单变量场PINNConstraint；calculation解释真实残差/规约/固定权重，不构造算子或批准物理适用性。",
                     "未知R保留数据依赖及未知总参数；valid/精确尺寸均不代表拟合、误差、稳定性、导出或生产准入。",
                     "设计推导不读数据/模型文件、不构造模型、不探测设备、不创建订单/Run；正式提交仍须原预检及执行复验。"])
