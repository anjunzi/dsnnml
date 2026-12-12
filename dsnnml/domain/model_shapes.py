"""Bounded static architecture explanations; no files, Torch or execution admission."""

import copy
import hashlib
import json
import math

from dsnnml.domain.algorithm_definition import (
    snapshot_dimension_plan,
    validate_algorithm_configuration,
    validate_algorithm_definition,
)
from dsnnml.domain.anomaly_parameters import anomaly_structure_defaults
from dsnnml.domain.cnn_architecture import cnn_parameter_count, validate_cnn_definition
from dsnnml.domain.cnn_geometry import ALL_AXES, AXIS_FIELDS, kernel_shape
from dsnnml.domain.fixed_pod_shapes import infer_projection
from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS as GNN_FIELDS
from dsnnml.domain.gnn_architecture import gnn_defaults, gnn_parameter_plan, validate_gnn_definition
from dsnnml.domain.gnn_geometry import annulus_neighbors
from dsnnml.domain.identification_shapes import infer_identification
from dsnnml.domain.image_classification import COMPONENT as IMAGE_COMPONENT
from dsnnml.domain.image_shapes import infer_image_shapes
from dsnnml.domain.lstm_architecture import (
    lstm_architecture_plan,
    lstm_parameter_plan,
    lstm_shape_parameter_plan,
    validate_lstm_definition,
)
from dsnnml.domain.modal_shapes import infer_modal
from dsnnml.domain.reduction_shapes import infer_dmd, infer_rbf
from dsnnml.domain.rom_shapes import infer_rom
from dsnnml.domain.sac_architecture import sac_parameter_plan, validate_sac_definition
from dsnnml.domain.sac_contract import DEFAULTS as SAC_DEFAULTS
from dsnnml.domain.shape_operations import MAX_DIMENSION, ShapeError
from dsnnml.domain.shape_operations import dimension as _dimension
from dsnnml.domain.transformer_architecture import (
    MAX_ATTENTION_SCORES,
    STRUCTURAL_FIELDS,
    transformer_parameter_plan,
    validate_transformer_definition,
)
from dsnnml.domain.transformer_architecture import (
    MAX_PARAMETERS as TRANSFORMER_MAX_PARAMETERS,
)

CONTRACT = "model-shapes-v1"


def _variables(parameters, name):
    values = parameters.get(name)
    if (not isinstance(values, list) or not 1 <= len(values) <= 4096
            or any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in values)
            or len({v.strip() for v in values}) != len(values)):
        raise ShapeError("必须提供1～4096个唯一、非空变量名。", "parameters." + name)
    try:
        for value in values:
            value.encode("utf-8")
    except UnicodeError as exc:
        raise ShapeError("变量名必须是有效UTF-8文本。", "parameters." + name) from exc
    return len(values)


def _cnn(parameters, dimensions, *, features_only=False):
    allowed = {"input_variables", "output_variables", "channels", "kernel_size", "component_definition"} | ALL_AXES
    unknown = set(parameters) - allowed
    if unknown:
        raise ShapeError("Shape只接收结构参数；训练参数应保留在生产单中。", "parameters." + sorted(unknown)[0])
    incoming, outgoing = _variables(parameters, "input_variables"), _variables(parameters, "output_variables")
    definition = None
    if "component_definition" in parameters:
        if {"channels", "kernel_size"} & set(parameters):
            raise ShapeError("自定义组件不能同时指定预置channels/kernel_size。", "parameters.component_definition")
        try:
            definition = validate_cnn_definition(parameters["component_definition"])
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ShapeError("组件定义不符合现有CNN合同：" + str(exc), "parameters.component_definition") from exc
        architecture = definition["architecture"]
    else:
        channels = parameters.get("channels", [64, 128, 256])
        if (not isinstance(channels, list) or not 1 <= len(channels) <= 8
                or any(type(v) is not int or not 1 <= v <= 512 for v in channels)):
            raise ShapeError("channels必须为1～8个1～512的整数。", "parameters.channels")
        kernel = parameters.get("kernel_size", 3)
        if type(kernel) is not int or kernel not in (1, 3, 5, 7):
            raise ShapeError("预置二维卷积核必须为1、3、5或7。", "parameters.kernel_size")
        architecture = {"blocks": [{"out_channels": v, "kernel_size": kernel,
                                   "batch_norm": True, "activation": "relu"} for v in channels],
                        "global_pool": "avg", "head": {"hidden_dims": [], "activation": "relu", "dropout": 0.}}
    dimension = architecture.get("spatial_dimension", 2)
    axes = {1: ["L"], 2: ["H", "W"], 3: ["D", "H", "W"]}[dimension]
    if (ALL_AXES - set(AXIS_FIELDS[dimension])) & set(parameters):
        raise ShapeError("网格轴与组件空间维度不一致。", "parameters")
    supplied = dimensions.get("spatial_shape")
    if supplied is not None and (not isinstance(supplied, list) or len(supplied) != dimension):
        raise ShapeError("spatial_shape长度须等于组件空间维度。", "task_dimensions.spatial_shape")
    spatial = []
    for i, (axis, field) in enumerate(zip(axes, AXIS_FIELDS[dimension])):
        configured = parameters.get(field)
        if field in parameters:
            if type(configured) is not int or not 2 <= configured <= MAX_DIMENSION:
                raise ShapeError("已配置网格轴必须是2～1000000整数。", "parameters." + field)
        value = supplied[i] if supplied is not None else configured if configured is not None else axis
        value = _dimension(value, axis, f"task_dimensions.spatial_shape[{i}]", minimum=2)
        if configured is not None and value != configured:
            raise ShapeError("任务维度与已有网格参数冲突，不能静默覆盖。", f"task_dimensions.spatial_shape[{i}]")
        spatial.append(value)
    try:
        total = cnn_parameter_count({"architecture": architecture}, incoming, outgoing)
    except ValueError as exc:
        raise ShapeError(str(exc), "parameters", "SHAPE_PARAMETER_BUDGET") from exc
    batch = _dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    shape = [batch, incoming, *spatial]
    first = list(shape)
    layers = []

    def add(path, operation, output, count=0, field="parameters", kind="module"):
        nonlocal shape
        layers.append({"index": len(layers), "module_path": path, "operation": operation,
                       "operation_kind": kind, "input_shape": list(shape), "output_shape": list(output),
                       "shape_status": "symbolic" if any(isinstance(v, str) for v in [*shape, *output]) else "exact",
                       "parameter_count": count, "source_field": field})
        shape = list(output)

    module_index = 0
    for index, block in enumerate(architecture["blocks"]):
        field = f"parameters.component_definition.architecture.blocks[{index}]" if definition else f"parameters.channels[{index}]"
        out = block["out_channels"]
        count = out * shape[1] * math.prod(kernel_shape(block["kernel_size"], dimension)) + out
        add(f"conv.{module_index}", f"Conv{dimension}d", [batch, out, *spatial], count, field)
        module_index += 1
        if block["batch_norm"]:
            add(f"conv.{module_index}", f"BatchNorm{dimension}d", shape, 2 * out, field)
            module_index += 1
        add(f"conv.{module_index}", "ReLU" if block["activation"] == "relu" else "Tanh", shape, field=field)
        module_index += 1
    width = shape[1]
    pool = "AdaptiveAvgPool" if architecture["global_pool"] == "avg" else "AdaptiveMaxPool"
    add("pool", f"{pool}{dimension}d", [batch, width, *([1] * dimension)])
    add(None, "Flatten", [batch, width], kind="functional")
    features = list(shape)
    if features_only:
        return {"input_shapes": {"input": first}, "output_shapes": {"features": features},
                "intermediate_shapes": {"pooled_features": features}, "layers": layers,
                "parameter_count": sum(layer["parameter_count"] for layer in layers),
                "definition_sha256": definition["definition_sha256"] if definition else None,
                "symbols": {v: "调用批量或空间尺寸声明。" for v in first if isinstance(v, str)}}
    head_index = 0
    head = architecture["head"]
    for index, out in enumerate(head["hidden_dims"]):
        field = f"parameters.component_definition.architecture.head.hidden_dims[{index}]"
        add(f"head.{head_index}", "Linear", [batch, out], width * out + out, field)
        head_index += 1
        add(f"head.{head_index}", "ReLU" if head["activation"] == "relu" else "Tanh", shape, field=field)
        head_index += 1
        if head["dropout"]:
            add(f"head.{head_index}", "Dropout", shape, field=field)
            head_index += 1
        width = out
    add(f"head.{head_index}" if definition else "head", "Linear", [batch, outgoing], width * outgoing + outgoing,
        "parameters.output_variables")
    if sum(layer["parameter_count"] for layer in layers) != total:
        raise RuntimeError("CNN shape count drifted from authoritative architecture contract")
    return {"input_shapes": {"input": first}, "output_shapes": {"predictions": shape},
            "intermediate_shapes": {"pooled_features": features}, "layers": layers, "parameter_count": total,
            "definition_sha256": definition["definition_sha256"] if definition else None,
            "symbols": {symbol: "运行时声明的" + symbol + "维度；不代表文件已验证。"
                        for symbol in first if isinstance(symbol, str)}}


def _lstm(parameters, dimensions, mode, *, bound_dimensions=None):
    allowed = {"input_variables", "output_variables", "hidden_dims", "dropout", "seq_len", "component_definition"}
    if set(parameters) - allowed:
        raise ShapeError("LSTM Shape只接收结构/窗口参数，不接受训练参数或未启用的attention_heads。",
                         "parameters." + sorted(set(parameters) - allowed)[0])
    incoming, outgoing = bound_dimensions or (_variables(parameters, "input_variables"), _variables(parameters, "output_variables"))
    definition = None
    try:
        if "component_definition" in parameters:
            if {"hidden_dims", "dropout"} & set(parameters):
                raise ShapeError("自定义LSTM不能同时指定hidden_dims/dropout。", "parameters.component_definition")
            if bound_dimensions:
                definition = validate_lstm_definition(parameters["component_definition"])
                plan = lstm_shape_parameter_plan(definition["architecture"]["hidden_dims"], incoming, outgoing)
            else:
                plan = lstm_architecture_plan(parameters["component_definition"], incoming, outgoing)
                definition = plan["definition"]
        else:
            rate = parameters.get("dropout", .1)
            if (type(rate) not in (int, float) or not math.isfinite(rate)
                    or not (0 <= rate < 1 if bound_dimensions else 0 <= rate <= .8)):
                raise ShapeError("dropout必须为[0,1)的有限数。" if bound_dimensions else "dropout必须为0～0.8的有限数。", "parameters.dropout")
            planner = lstm_shape_parameter_plan if bound_dimensions else lstm_parameter_plan
            plan = planner(parameters.get("hidden_dims", [256, 128, 64]), incoming, outgoing)
    except ShapeError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        code = "SHAPE_PARAMETER_BUDGET" if "parameter budget" in str(exc) else "SHAPE_INPUT_INVALID"
        field = "parameters.component_definition" if "component_definition" in parameters else "parameters.hidden_dims"
        raise ShapeError("LSTM结构不符合现有合同：" + str(exc), field, code) from exc
    if "seq_len" in parameters and (type(parameters["seq_len"]) is not int
                                    or not 1 <= parameters["seq_len"] <= MAX_DIMENSION):
        raise ShapeError("seq_len必须为1～1000000整数。", "parameters.seq_len")
    batch = _dimension(dimensions.get("batch", 1 if mode == "step" else "B"), "B", "task_dimensions.batch")
    if mode == "step":
        if batch != 1:
            raise ShapeError("step按现有初始化状态合同只解释batch=1。", "task_dimensions.batch")
        time = 1
        shape = [1, incoming]
    else:
        time = _dimension(dimensions.get("sequence_length", parameters.get("seq_len", "T")),
                          "T", "task_dimensions.sequence_length")
        if "seq_len" in parameters and time != parameters["seq_len"]:
            raise ShapeError("sequence_length与声明的seq_len冲突，不能静默覆盖。", "task_dimensions.sequence_length")
        shape = [batch, time, incoming]
    inputs, outputs, layers = {"input": list(shape)}, {}, []

    def add(path, operation, output, count=0, field="parameters", state_in=None, state_out=None):
        nonlocal shape
        layers.append({"index": len(layers), "module_path": path, "operation": operation,
                       "operation_kind": "module" if path else "functional",
                       "input_shape": list(shape), "output_shape": list(output),
                       "shape_status": "data_dependent" if "R" in [*shape, *output] else "symbolic" if any(isinstance(v, str) for v in [*shape, *output]) else "exact",
                       "parameter_count": count, "source_field": field,
                       "state_input_shapes": state_in or {}, "state_output_shapes": state_out or {}})
        shape = list(output)

    add(None, "NormalizeInput", shape, field="model.input_mean/input_std")
    if mode == "step":
        add(None, "Unsqueeze", [1, 1, incoming], field="mode")
    for index, layer in enumerate(plan["layers"]):
        width = layer["hidden_dim"]
        states = {f"state.h[{index}]": [1, batch, width], f"state.c[{index}]": [1, batch, width]}
        if mode == "step":
            inputs.update(states)
            outputs.update(copy.deepcopy(states))
        field = ("parameters.component_definition.architecture.hidden_dims" if definition
                 else "parameters.hidden_dims") + f"[{index}]"
        add(layer["module"], "LSTM", [batch, time, width], layer["parameter_count"], field,
            states if mode == "step" else {}, states)
        add("inter_dropout", "Dropout", shape, field=("parameters.component_definition.architecture.dropout"
                                                       if definition else "parameters.dropout"))
    features = list(shape)
    if mode == "step":
        # Phase 1 carries the empty init_inference_state cache unchanged; no attention is mounted.
        inputs["state.kv_cache"] = [1, 0, plan["layers"][-1]["hidden_dim"]]
        outputs["state.kv_cache"] = list(inputs["state.kv_cache"])
        add(None, "SelectTimeStep", [1, plan["layers"][-1]["hidden_dim"]], field="mode")
    add("output_proj", "Linear", [*shape[:-1], outgoing], plan["output_projection_parameters"],
        "parameters.output_variables")
    add(None, "DenormalizeOutput", shape, field="model.output_mean/output_std")
    outputs["predictions"] = shape
    return {"input_shapes": inputs, "output_shapes": outputs,
            "intermediate_shapes": {"sequence_features": features}, "layers": layers,
            "parameter_count": plan["parameter_count"],
            "definition_sha256": definition["definition_sha256"] if definition else None,
            "symbols": {v: "运行时声明的" + v + "维度；不代表数据文件已验证。"
                        for v in inputs["input"] if isinstance(v, str)},
            "limitations": ["仅解释现有Phase 1；attention=None，未启用的注意力不计入结构或参数。",
                            "forward返回完整[B,T,K]，逐层h/c会被丢弃；不擅自选择最后时刻。",
                            "step为batch=1且使用init_inference_state初始空cache的连续路径，缓存原样传回；不描述手造状态或注意力路径。",
                            "包含模型内归一化/反归一化，统计缓冲区不计为可学习参数；eval时Dropout仍调用但不丢弃。",
                            "声明窗口可省略而保留T；范围仅保护静态解释，不是生产准入、显存或训练成功保证。"]}


def _transformer(parameters, dimensions):
    allowed = {"sensor_variables", "seq_len", "component_definition", *STRUCTURAL_FIELDS}
    if set(parameters) - allowed:
        raise ShapeError("Transformer Shape只接收传感器、窗口和已有结构字段，不接收阈值或训练参数。",
                         "parameters." + sorted(set(parameters) - allowed)[0])
    sensors = _variables(parameters, "sensor_variables")
    if "max_len" in parameters:
        raise ShapeError("预置执行器max_len来自seq_len；独立max_len只能在保存的自定义定义内设置。", "parameters.max_len")
    if "seq_len" in parameters and (type(parameters["seq_len"]) is not int or not 2 <= parameters["seq_len"] <= 4096):
        raise ShapeError("seq_len必须是2～4096整数。", "parameters.seq_len")
    time = _dimension(dimensions.get("sequence_length", parameters.get("seq_len", "T")),
                      "T", "task_dimensions.sequence_length", minimum=2)
    if "seq_len" in parameters and time != parameters["seq_len"]:
        raise ShapeError("sequence_length与声明的seq_len冲突。", "task_dimensions.sequence_length")
    definition = None
    try:
        if "component_definition" in parameters:
            if set(parameters) & set(STRUCTURAL_FIELDS):
                raise ShapeError("自定义Transformer不能混传预置结构字段。", "parameters.component_definition")
            definition = validate_transformer_definition(parameters["component_definition"])
            arch = definition["architecture"]
        else:
            arch = dict(anomaly_structure_defaults(), contract="transformer-reconstruction-v1",
                        max_len=time if type(time) is int else None)
            arch.update({key: parameters[key] for key in STRUCTURAL_FIELDS if key in parameters})
        # Bind no fictitious task window merely to compute a parameter count.
        plan = transformer_parameter_plan(arch, sensors, None, allow_unbound_window=not bool(definition))
    except ShapeError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        code = "SHAPE_PARAMETER_BUDGET" if "budget" in str(exc) else "SHAPE_INPUT_INVALID"
        raise ShapeError("Transformer结构不符合现有合同：" + str(exc), "parameters", code) from exc
    batch = _dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    if type(time) is int:
        try:
            plan = transformer_parameter_plan(arch, sensors, time)
        except ValueError as exc:
            code = "SHAPE_ATTENTION_BUDGET" if "budget" in str(exc) else "SHAPE_INPUT_INVALID"
            raise ShapeError("Transformer窗口不符合现有合同：" + str(exc), "task_dimensions.sequence_length", code) from exc
    d, f, heads = arch["d_model"], arch["ffn_dim"], arch["n_heads"]
    shape, layers = [batch, time, sensors], []
    first = list(shape)
    prefix = "parameters.component_definition.architecture" if definition else "parameters"

    def add(path, operation, output, count=0, field=None, side=None, parameter_shapes=None, logical=None):
        nonlocal shape
        layers.append({"index": len(layers), "module_path": path, "operation": operation,
                       "operation_kind": "module" if path else "functional",
                       "input_shape": list(shape), "output_shape": list(output),
                       "shape_status": "symbolic" if any(isinstance(v, str) for v in [*shape, *output]) else "exact",
                       "parameter_count": count, "source_field": field or prefix,
                       "side_input_shapes": {"residual": list(shape)} if side else {},
                       "side_input_sources": {"residual": side} if side else {},
                       "parameter_shapes": parameter_shapes or {}, "logical_shapes": logical or {}})
        shape = list(output)

    add("input_proj", "Linear", [batch, time, d], sensors * d + d, "parameters.sensor_variables")
    position_count = None if arch["max_len"] is None else arch["max_len"] * d
    add("pos_enc", "DualPositionalEncoding", shape, position_count,
        prefix + ".max_len" if definition else "parameters.seq_len/task_dimensions.sequence_length",
        parameter_shapes={"pos_enc.learnable": [arch["max_len"] if arch["max_len"] is not None else "T", d]})
    for i in range(arch["n_layers"]):
        root = f"encoder.layers.{i}"
        residual = f"layers[{len(layers) - 1}].output_shape"
        add(root + ".norm1", "LayerNorm", shape, 2 * d, prefix + ".d_model")
        add(root + ".self_attn", "MultiheadAttention", shape, 4 * d * d + 4 * d, prefix + ".n_heads",
            parameter_shapes={root + ".self_attn.in_proj_weight": [3 * d, d],
                              root + ".self_attn.in_proj_bias": [3 * d],
                              root + ".self_attn.out_proj.weight": [d, d],
                              root + ".self_attn.out_proj.bias": [d]},
            logical={"query_heads": [batch, heads, time, d // heads],
                     "key_heads": [batch, heads, time, d // heads],
                     "value_heads": [batch, heads, time, d // heads],
                     "attention_scores": [batch, heads, time, time]})
        add(root + ".dropout1", "Dropout", shape, field=prefix + ".dropout")
        add(None, "ResidualAdd", shape, side=residual)
        residual = f"layers[{len(layers) - 1}].output_shape"
        add(root + ".norm2", "LayerNorm", shape, 2 * d, prefix + ".d_model")
        add(root + ".linear1", "Linear", [batch, time, f], d * f + f, prefix + ".ffn_dim")
        add(None, "GELU", shape)
        add(root + ".dropout", "Dropout", shape, field=prefix + ".dropout")
        add(root + ".linear2", "Linear", [batch, time, d], f * d + d, prefix + ".ffn_dim")
        add(root + ".dropout2", "Dropout", shape, field=prefix + ".dropout")
        add(None, "ResidualAdd", shape, side=residual)
    features = list(shape)
    add("output_proj", "Linear", [batch, time, sensors], d * sensors + sensors, "parameters.sensor_variables")
    if plan["parameter_count"] is not None and sum(layer["parameter_count"] for layer in layers) != plan["parameter_count"]:
        raise RuntimeError("Transformer shape count drifted from authoritative architecture contract")
    symbols = {v: "运行时声明的" + v + "维度；不代表文件已验证。" for v in first if isinstance(v, str)}
    if time == "T":
        bound = min(arch["max_len"] or 4096, math.isqrt(MAX_ATTENTION_SCORES // heads))
        if not definition:
            base = sum(layer["parameter_count"] or 0 for layer in layers)
            bound = min(bound, (TRANSFORMER_MAX_PARAMETERS - base) // d)
        symbols["T"] = f"未绑定的序列长度；必须满足2≤T≤{bound}（窗口、参数及每样本注意力预算），绑定后须重新校验。"
    return {"input_shapes": {"input": first}, "output_shapes": {"reconstruction": shape},
            "intermediate_shapes": {"encoded_sequence": features}, "layers": layers,
            "parameter_count": plan["parameter_count"], "symbols": symbols,
            "definition_sha256": definition["definition_sha256"] if definition else None,
            "limitations": ["整窗双向Pre-LN/GELU重构，不是因果预测，不提供step或KV缓存。",
                            "预置默认结构复用生产执行器，max_len等于任务窗口；窗口未绑定时位置编码及总参数数为null，不伪造精确数量。自定义max_len来自不可变定义。",
                            "位置编码包含固定正弦buffer及可学习参数；参数数仅计可学习部分。",
                            "MultiheadAttention行含QKV和out_proj参数，out_proj在PyTorch内由函数调用，不另造模块调用行。",
                            "logical_shapes是多头计算的逻辑尺寸，不是返回张量或分配记录；need_weights=False，融合内核可能不物化分数矩阵。",
                            "逐层为等价非融合语义；PyTorch eval可融合执行，模块钩子不保证全部触发。残差来源在side_input_sources中。",
                            "仅forward重构，不包含anomaly_score/detect的误差聚合或阈值判定；Shape不是生产资格或内存保证。"]}


def _gnn(parameters, dimensions):
    allowed = {"condition_variables", "field_variables", "n_rings", "n_sectors", "n_vars", "component_definition", *GNN_FIELDS}
    if set(parameters) - allowed:
        raise ShapeError("GNN Shape仅接收结构和变量字段；POD实际秩在task_dimensions.pod_modes声明，不接收训练参数。",
                         "parameters." + sorted(set(parameters) - allowed)[0])
    cond = _variables(parameters, "condition_variables")
    variables = _variables(parameters, "field_variables")
    defaults = gnn_defaults()
    rings, sectors = parameters.get("n_rings", defaults["n_rings"]), parameters.get("n_sectors", defaults["n_sectors"])
    n_vars = parameters.get("n_vars", variables)
    if type(n_vars) is not int or n_vars != variables:
        raise ShapeError("n_vars须为整数且等于field_variables数量。", "parameters.n_vars")
    rank = _dimension(dimensions.get("pod_modes", "R"), "R", "task_dimensions.pod_modes")
    definition = None
    try:
        if "component_definition" in parameters:
            if set(parameters) & set(GNN_FIELDS):
                raise ShapeError("自定义GNN不能混传预置结构字段。", "parameters.component_definition")
            definition = validate_gnn_definition(parameters["component_definition"])
            arch = definition["architecture"]
        else:
            arch = dict(contract="gnn-annulus-v1", **{key: parameters.get(key, defaults[key]) for key in GNN_FIELDS})
        plan = gnn_parameter_plan(arch, cond_dim=cond, n_rings=rings, n_sectors=sectors, n_vars=n_vars,
                                  pod_modes=None if rank == "R" else rank, canonical_inactive=bool(definition))
    except ShapeError:
        raise
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        code = "SHAPE_PARAMETER_BUDGET" if "budget" in str(exc) else "SHAPE_INPUT_INVALID"
        raise ShapeError("GNN结构/拓扑/秩不符合现有合同：" + str(exc),
                         "task_dimensions.pod_modes" if "pod_modes" in str(exc) or "POD dimensions" in str(exc) else "parameters", code) from exc
    batch = _dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    nodes, h, heads = plan["graph_nodes"], arch["hidden_dim"], arch["n_heads"]
    gat = arch["aggregator"] == "gat"
    neighbors = annulus_neighbors(rings, sectors, include_self=gat)
    degree = max(map(len, neighbors))
    buffers = {"adjacency": [nodes, nodes], "node_pos": [nodes, 3],
               "field_mean": [nodes * n_vars], "basis": [nodes * n_vars, rank]}
    if gat:
        buffers.update(nbr_idx=[nodes, degree], nbr_mask=[nodes, degree])
    values = {"input_shapes.input": [batch, cond], **{"buffer_shapes." + k: v for k, v in buffers.items()}}
    layers = []
    prefix = "parameters.component_definition.architecture" if definition else "parameters"

    def add(path, op, output, source, count=0, side=None, params=None, field=None):
        sides = side or {}
        incoming = list(values[source])
        shape_values = incoming + list(output)
        status = "data_dependent" if "R" in shape_values else "symbolic" if any(isinstance(v, str) for v in shape_values) else "exact"
        layers.append({"index": len(layers), "module_path": path, "operation": op,
                       "operation_kind": "module" if path else "functional", "input_source": source,
                       "input_shape": incoming, "output_shape": list(output), "shape_status": status,
                       "parameter_count": count, "source_field": field or prefix,
                       "side_input_shapes": {k: list(values[v]) for k, v in sides.items()},
                       "side_input_sources": dict(sides), "parameter_shapes": params or {}})
        reference = f"layers[{len(layers) - 1}].output_shape"
        values[reference] = list(output)
        return reference

    positions = add(None, "BroadcastNodePositions", [batch, nodes, 3], "buffer_shapes.node_pos", field="parameters.n_rings/n_sectors")
    conditions = add(None, "BroadcastConditions", [batch, nodes, cond], "input_shapes.input", field="parameters.condition_variables")
    feature = add(None, "Concatenate", [batch, nodes, cond + 3], conditions, side={"positions": positions})
    feature = add("input_proj", "Linear", [batch, nodes, h], feature, (cond + 4) * h)
    node_features = list(values[feature])
    for i in range(arch["n_layers"]):
        root = f"layers.{i}"
        if not gat:
            mean = add(None, "NeighborhoodMean", [batch, nodes, h], feature, side={"adjacency": "buffer_shapes.adjacency"})
            own = add(root + ".lin_self", "Linear", [batch, nodes, h], feature, h * h + h)
            other = add(root + ".lin_neigh", "Linear", [batch, nodes, h], mean, h * h)
            feature = add(None, "AddSelfAndNeighbors", [batch, nodes, h], own, side={"neighbors": other})
        else:
            projection = add(root + ".proj", "Linear", [batch, nodes, h], feature, h * h + h)
            split = add(None, "SplitHeads", [batch, nodes, heads, h // heads], projection)
            gathered = add(None, "GatherNeighbors", [batch, nodes, degree, heads, h // heads], split,
                           side={"indices": "buffer_shapes.nbr_idx"})
            own = add(None, "SourceAttentionScore", [batch, nodes, heads], split, h,
                      params={root + ".attn_src": [heads, h // heads]})
            other = add(None, "NeighborAttentionScore", [batch, nodes, degree, heads], gathered, h,
                        params={root + ".attn_dst": [heads, h // heads]})
            own = add(None, "UnsqueezeSourceScore", [batch, nodes, 1, heads], own)
            score = add(None, "AddAttentionScores", [batch, nodes, degree, heads], own, side={"neighbors": other})
            score = add(root + ".leaky", "LeakyReLU", [batch, nodes, degree, heads], score, field=prefix + ".attn_leaky_slope")
            score = add(None, "AddBroadcastNeighborMask", [batch, nodes, degree, heads], score,
                        side={"mask": "buffer_shapes.nbr_mask"})
            weights = add(None, "SoftmaxNeighbors", [batch, nodes, degree, heads], score)
            feature = add(None, "WeightedNeighborSum", [batch, nodes, heads, h // heads], weights,
                          side={"values": gathered})
            feature = add(None, "MergeHeads", [batch, nodes, h], feature)
        feature = add(None, "ReLU", [batch, nodes, h], feature)
        feature = add("dropout", "Dropout", [batch, nodes, h], feature, field=prefix + ".dropout")
    pooled = add(None, "MeanNodes", [batch, h], feature)
    feature = add("readout.0", "Linear", [batch, h], pooled, h * h + h)
    feature = add("readout.1", "ReLU", [batch, h], feature)
    final = add("readout.2", "Linear", [batch, rank], feature, None if rank == "R" else (h + 1) * rank,
                params={"readout.2.weight": [rank, h], "readout.2.bias": [rank]}, field="task_dimensions.pod_modes")
    if plan["parameter_count"] is not None and sum(v["parameter_count"] for v in layers) != plan["parameter_count"]:
        raise RuntimeError("GNN Shape count drifted from authoritative architecture contract")
    symbols = {"B": "运行时批量，不代表文件已验证。"} if batch == "B" else {}
    dependency = {}
    if rank == "R":
        reason = f"POD实际拟合秩尚未提供；1≤R≤{min(512, nodes * n_vars)}，还受样本与拟合结果限制。不得用模型类默认12或能量阈值猜秩。"
        symbols["R"] = reason
        dependency["R"] = reason
    return {"input_shapes": {"input": [batch, cond]}, "output_shapes": {"coefficients": values[final]},
            "intermediate_shapes": {"embedded_nodes": node_features, "pooled_features": [batch, h]},
            "layers": layers, "parameter_count": plan["parameter_count"], "buffer_shapes": buffers,
            "definition_sha256": definition["definition_sha256"] if definition else None,
            "symbols": symbols, "data_dependencies": dependency,
            "shape_status": "data_dependent" if rank == "R" else "symbolic" if symbols else "exact",
            "topology": {"kind": "annulus", "aggregator": arch["aggregator"], "node_count": nodes,
                         "directed_edge_count": sum(map(len, neighbors)), "max_neighbors": degree,
                         "n_rings": rings, "n_sectors": sectors, "field_dimension": nodes * n_vars},
            "limitations": ["forward输出POD系数[B,R]，不是全场；reconstruct/reconstruct_channels及依赖挂载的step未在此调用模式中执行或批准。",
                            "R整数只作为调用方维度声明，不证明已拟合POD或基底已挂载；本接口不读文件、不拟合或构造模型。",
                            "buffer_shapes说明结构尺寸，不证明缓冲区内容有效；basis/field_mean初始为零，不能据此宣称重建可用。",
                            "固定环面拓扑：GAT显式含自环，SAGE仅按周向/径向邻接（单扇区环绕可产生自环）；周向重复邻居去重。",
                            "side_input_sources/input_source标注实际分支；GAT注意力向量计在函数式打分行，不再按容器重复计数。",
                            "预置SAGE的n_heads/attn_leaky_slope不参与运算；自定义仍要求既有规范值1/0.2，不因Shape放宽定义合同。",
                            "静态规模保护：最多1024节点、512模态、500万参数；不是生产准入、显存或延迟保证。"]}


def _sac(parameters, dimensions, mode):
    unknown = set(parameters) - {"hidden", "component_definition"}
    if unknown:
        raise ShapeError("SAC Shape仅接收hidden或保存的component_definition；不接收环境或训练参数。",
                         "parameters." + sorted(unknown)[0])
    sizes = {}
    for key in ("state_dim", "action_dim"):
        value = dimensions.get(key)
        if type(value) is not int or not 1 <= value <= 16:
            raise ShapeError("须显式声明1～16整数；本接口不读取环境矩阵推断维度。", "task_dimensions." + key)
        sizes[key] = value
    definition = None
    if "component_definition" in parameters:
        if "hidden" in parameters:
            raise ShapeError("保存自定义SAC与预置hidden互斥。", "parameters.component_definition")
        try:
            definition = validate_sac_definition(parameters["component_definition"])
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ShapeError("SAC定义不符合现有合同：" + str(exc), "parameters.component_definition") from exc
        architecture = definition["architecture"]
    else:
        hidden = parameters.get("hidden", SAC_DEFAULTS["hidden"])
        if type(hidden) is not int or not 1 <= hidden <= 256:
            raise ShapeError("hidden须为1～256整数，预置生产默认32，两层同宽。", "parameters.hidden")
        architecture = dict(contract="sac-mlp-v1", actor_hidden_dims=[hidden, hidden],
                            critic_hidden_dims=[hidden, hidden], activation="relu")
    try:
        plan = sac_parameter_plan(architecture, **sizes)
    except ValueError as exc:
        raise ShapeError("SAC结构超过现有规划范围：" + str(exc), "parameters", "SHAPE_PARAMETER_BUDGET") from exc
    batch = _dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")
    states, actions = sizes["state_dim"], sizes["action_dim"]
    inputs = {"state": [batch, states]}
    if mode == "networks":
        inputs["action"] = [batch, actions]
    values = {"input_shapes." + key: shape for key, shape in inputs.items()}
    if mode == "networks":
        values["parameter_shapes.log_alpha"] = [1]
    layers = []

    def add(path, operation, shape, source, count=0, *, group, side=None, params=None, field):
        side = side or {}
        index = len(layers)
        layers.append(dict(index=index, module_path=path, operation=operation,
            operation_kind="module" if path else "functional", input_shape=list(values[source]),
            output_shape=list(shape), input_source=source, parameter_count=count, source_field=field,
            shape_status="symbolic" if "B" in shape else "exact", call_group=group,
            side_input_sources=side, side_input_shapes={key: list(values[ref]) for key, ref in side.items()},
            parameter_shapes=params or {}))
        ref = f"layers[{index}].output_shape"
        values[ref] = list(shape)
        return ref

    def linear_rows(rows, source, field, group):
        for row in rows:
            source = add(row["module"], "Linear", [batch, row["output_dim"]], source,
                         row["parameter_count"], group=group, field=field)
            if row["operation"] == "Linear+ReLU":
                parent, index = row["module"].rsplit(".", 1)
                source = add(parent + "." + str(int(index) + 1), "ReLU", values[source], source,
                             group=group, field=field)
        return source

    actor_field = "parameters.component_definition.architecture.actor_hidden_dims" if definition else "parameters.hidden"
    critic_field = "parameters.component_definition.architecture.critic_hidden_dims" if definition else "parameters.hidden"
    actor_group = "policy.forward" if mode == "policy" else "actor.forward"
    body = linear_rows(plan["actor_layers"][:-2], "input_shapes.state", actor_field, actor_group)
    mean = linear_rows(plan["actor_layers"][-2:-1], body, actor_field, actor_group)
    log_std = linear_rows(plan["actor_layers"][-1:], body, actor_field, actor_group)
    log_std = add(None, "ClampLogStd[-20,2]", [batch, actions], log_std, group=actor_group, field=actor_field)
    outputs = {}
    if mode == "policy":
        final = add(None, "Tanh", [batch, actions], mean, group=actor_group, field=actor_field)
        outputs["action"] = values[final]
        count = plan["policy_module_parameter_count"]
    else:
        outputs.update(actor_mean=values[mean], actor_log_std=values[log_std])
        for critic in plan["critics"]:
            name = critic["module"]
            source = add(None, "ConcatenateStateAction", [batch, states + actions], "input_shapes.state",
                         group=name + ".forward", side={"action": "input_shapes.action"}, field=critic_field)
            final = linear_rows(critic["layers"], source, critic_field, name + ".forward")
            outputs[name] = values[final]
        final = add(None, "ExpTemperature", [1], "parameter_shapes.log_alpha", 1,
                    group="agent.alpha", params={"log_alpha": [1]}, field="fixed_semantics.temperature")
        outputs["alpha"] = values[final]
        count = plan["total_network_parameter_count"]
    if sum(row["parameter_count"] for row in layers) != count:
        raise RuntimeError("SAC Shape count drifted from authoritative architecture contract")
    return dict(input_shapes=inputs, output_shapes=outputs, intermediate_shapes={"actor_features": values[body]},
        layers=layers, parameter_count=count, definition_sha256=definition["definition_sha256"] if definition else None,
        symbols={"B": "运行时批量；不是交互步数或环境数量。"} if batch == "B" else {},
        execution_scope="single_call" if mode == "policy" else "network_inventory",
        parameter_shapes={"log_alpha": [1]} if mode == "networks" else {},
        parameter_summary={key: plan[key] for key in (
            "actor_parameter_count", "critic_parameter_count", "temperature_parameter_count",
            "optimizer_parameter_count", "target_parameter_count", "total_network_parameter_count",
            "policy_module_parameter_count", "deterministic_path_parameter_count")},
        limitations=["SACAgent没有统一forward；networks分别解释Actor、q1/q2、q1_t/q2_t及alpha，不是一次update或执行图。",
                     "policy对应DeterministicSACPolicy.forward：Actor双头均执行，但仅tanh(mean)决定输出；log_std仍保存在模块内。",
                     "networks中的各Critic都接受独立输入state/action；目标网络软更新，不属于优化器参数，但仍占参数存储。",
                     "log_alpha是一个可训练叶张量而非nn.Module；ExpTemperature为函数式属性，alpha形状[1]不带批量轴。",
                     "parameter_count只统计当前视图逐层拥有的参数；parameter_summary是完整智能体的分项，不能相互相加。",
                     "默认结构复用生产hidden=32而非类默认256；状态/动作维度来自显式声明，不证明offline-control-v1环境有效。",
                     "本批不展开随机sample/select_action、损失、反向传播、优化器或软更新过程；不批准真实设备控制。"])


def _pod(component, parameters, dimensions, mode):
    decoder = component == "PODDecoder"
    allowed = set() if decoder else {"n_modes", "energy_threshold", "component_definition"}
    if set(parameters) - allowed:
        raise ShapeError("POD只接收受控配置；Decoder沿用上游基底，不单独配置或拟合。",
                         "parameters." + sorted(set(parameters) - allowed)[0])
    definition = None
    if "component_definition" in parameters:
        if {"n_modes", "energy_threshold"} & set(parameters):
            raise ShapeError("派生POD定义与配置字段互斥。", "parameters.component_definition")
        try:
            definition = validate_algorithm_definition(parameters["component_definition"])
            if definition["base_component"] != "PODReducer":
                raise ValueError("base_component must be PODReducer")
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise ShapeError("POD定义不符合既有配置合同：" + str(exc), "parameters.component_definition") from exc
        config = definition["configuration"]
    else:
        try:
            config = validate_algorithm_configuration("PODReducer", dict(contract="pod-configuration-v1",
                n_modes=parameters.get("n_modes"), energy_threshold=parameters.get("energy_threshold", .99)))
        except ValueError as exc:
            field = "energy_threshold" if "energy_threshold" in str(exc) else "n_modes"
            raise ShapeError("POD配置不符合既有范围：" + str(exc), "parameters." + field) from exc
    features = dimensions.get("features")
    if type(features) is not int or not 1 <= features <= MAX_DIMENSION:
        raise ShapeError("features须为1～1000000整数，表示全场最后一轴D。", "task_dimensions.features")
    samples = dimensions.get("fit_samples")
    if "fit_samples" in dimensions and (type(samples) is not int or not 2 <= samples <= MAX_DIMENSION):
        raise ShapeError("fit_samples须为2～1000000整数，是实际用于POD拟合的样本数，不是批量或原文件总行数。",
                         "task_dimensions.fit_samples")
    declared = dimensions.get("pod_modes", "R")
    if declared != "R" and (type(declared) is not int or not 1 <= declared <= MAX_DIMENSION):
        raise ShapeError("pod_modes须为正整数或R。", "task_dimensions.pod_modes")
    configured = config["n_modes"]
    if configured is not None and declared != "R" and configured != declared:
        raise ShapeError("已声明模态数与配置n_modes冲突，不能覆盖保存的定义。", "task_dimensions.pod_modes")
    rank = configured if configured is not None else declared
    try:
        plan = snapshot_dimension_plan("PODReducer", None if rank == "R" else rank,
                                       samples=samples, features=features)
    except ValueError as exc:
        budget = "budget" in str(exc)
        raise ShapeError("POD尺寸超出既有规划范围：" + str(exc),
                         "task_dimensions" if budget else "parameters.n_modes" if configured is not None else "task_dimensions.pod_modes",
                         "SHAPE_ELEMENT_BUDGET" if budget else "SHAPE_INPUT_INVALID") from exc
    leading = [_dimension(dimensions.get("batch", "B"), "B", "task_dimensions.batch")]
    if "sequence_length" in dimensions:
        leading.append(_dimension(dimensions["sequence_length"], "T", "task_dimensions.sequence_length"))
    input_key = "coefficients" if mode == "decode" else "field"
    inputs = {input_key: leading + [rank if mode == "decode" else features]}
    buffers = {"field_mean": [features], "basis": [features, rank]}
    if not decoder:
        buffers["explained_var"] = [rank]
    values = {**{"input_shapes." + k: v for k, v in inputs.items()},
              **{"buffer_shapes." + k: v for k, v in buffers.items()}}
    layers = []
    field = "parameters.component_definition.configuration" if definition else "parameters.n_modes"
    if decoder or configured is None:
        field = "task_dimensions.pod_modes"

    def add(operation, shape, source, side=None):
        side = side or {}
        in_shape = values[source]
        sides = {key: list(values[ref]) for key, ref in side.items()}
        all_axes = in_shape + shape + [axis for axes in sides.values() for axis in axes]
        status = "data_dependent" if "R" in all_axes else "symbolic" if any(isinstance(v, str) for v in all_axes) else "exact"
        index = len(layers)
        layers.append(dict(index=index, module_path=None, operation=operation, operation_kind="functional",
            input_shape=list(in_shape), output_shape=list(shape), input_source=source, side_input_sources=side,
            side_input_shapes=sides, parameter_count=0, shape_status=status, source_field=field,
            call_group="PODReducer." + mode))
        ref = f"layers[{index}].output_shape"
        values[ref] = list(shape)
        return ref

    source = "input_shapes." + input_key
    intermediate = {}
    if mode in ("encode", "forward"):
        source = add("SubtractFieldMean", leading + [features], source, {"mean": "buffer_shapes.field_mean"})
        source = add("MatMulBasis", leading + [rank], source, {"basis": "buffer_shapes.basis"})
        intermediate["coefficients"] = values[source]
    if mode in ("decode", "forward"):
        transposed = add("TransposeBasis", [rank, features], "buffer_shapes.basis")
        source = add("MatMulTransposedBasis", leading + [features], source, {"basis_transposed": transposed})
        source = add("AddFieldMean", leading + [features], source, {"mean": "buffer_shapes.field_mean"})
    symbols = {key: meaning for key, meaning in (("B", "调用批量，不是POD拟合样本数。"), ("T", "可选序列轴；逐末轴投影，不改变POD基。")) if key in leading}
    dependencies = {}
    if rank == "R":
        dependencies["R"] = f"实际模态数依赖上游POD拟合，1≤R≤{plan['available_modes']}；仅尺寸上界，不是数值秩或能量保证。"
        symbols.update(dependencies)
    return dict(input_shapes=inputs, output_shapes={"coefficients" if mode == "encode" else "reconstruction": values[source]},
        intermediate_shapes=intermediate, layers=layers, buffer_shapes=buffers, parameter_count=0,
        definition_sha256=definition["definition_sha256"] if definition else None, symbols=symbols,
        data_dependencies=dependencies, shape_status="data_dependent" if dependencies else "symbolic" if symbols else "exact",
        limitations=["PODReducer.forward先encode后decode，输出全场；encode才输出系数。PODDecoder仅解释上游PODReducer.decode，不是独立新网络。",
                     "field_mean/basis/explained_var是拟合缓冲区，参数数为0；不是没有拟合成本、内存或数据依赖。",
                     "features是已展平全场最后一轴D；本接口不替调用方展平网格或改变变量顺序。可选序列轴只沿末轴投影。",
                     "fit_samples可省略；给出时必须是切分后实际拟合样本数，不自动套用生产单的80%切分规则。",
                     "配置n_modes固定时不按阈值猜秩；自动选阶保留R，显式pod_modes是声明而非已拟合证据。",
                     "保留模态数上限min(拟合样本数,D)，不能机械改为N-1；源码允许保留退化奇异方向，实际能量/有效数值秩另验。",
                     "沿用快照/基底规划元素预算16777216；未知样本不估算快照规模，未知秩用基底上界检查，不代表峰值内存或生产准入。",
                     "Decoder只沿用上游同一个基底/均值；尺寸一致不证明基底身份、POD拟合或固定组合可执行。"])


def _empty_report(component, mode):
    return {"schema_version": "1.0", "contract": CONTRACT, "component": component,
              "mode": mode, "valid": False, "shape_status": "unresolved", "side_effects": False,
              "dispatch_authorized": False, "input_shapes": {}, "output_shapes": {},
              "intermediate_shapes": {}, "layers": [], "parameter_count": None,
              "definition_sha256": None, "request_sha256": None, "symbols": {}, "error_items": [],
              "limitations": ["仅解释当前支持的模型调用/算法阶段，不含训练数据归一化或物理值ONNX包装。",
                              "形状与参数量不是生产准入、显存估计或训练成功保证。"]}


def infer_bound_lstm_shapes(parameters, dimensions, input_dim, output_dim, *, mode="forward"):
    """Internal fixed-composition seam; not a new public arbitrary-width API."""
    result = _empty_report("LSTMBlackbox", mode)
    inferred = _lstm(parameters, dimensions, mode, bound_dimensions=(input_dim, output_dim))
    result.update(inferred)
    dependent = input_dim == "R" or output_dim == "R"
    result.update(valid=True, shape_status="data_dependent" if dependent else "symbolic" if result["symbols"] else "exact")
    result["data_dependencies"] = {"R": "组合共享拟合POD阶数；影响首层或输出层参数数，实际拟合后须重验预算。"} if dependent else {}
    result["symbols"].update(result["data_dependencies"])
    result["limitations"].append("内部组合绑定实际宽度或未知R；请求摘要由外层图报告提供，不伪造变量名称或独立组件身份。")
    return result


def infer_model_shapes(component, parameters, task_dimensions=None, *, mode="forward"):
    """Explain an existing model call, not physical export or production readiness."""
    result = _empty_report(component, mode)
    try:
        if component not in {"CNNFieldEncoder", "LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel", "SACAgent", "PODReducer", "PODDecoder", "DMDReducer", "RBFLifter", "KrylovReducer", "BalancedTruncationReducer", "ModalTruncationCompensator", "PODProjection", "PODIdentification", IMAGE_COMPONENT}:
            raise ShapeError("该组件尚未接入统一逐层Shape推导。", "component", "SHAPE_COMPONENT_UNSUPPORTED")
        allowed_modes = {"policy", "networks"} if component == "SACAgent" else (
            {"forward", "step"} if component == "LSTMBlackbox" else {"forward"})
        if component in ("PODReducer", "PODDecoder"):
            allowed_modes = {"decode"} if component == "PODDecoder" else {"forward", "encode", "decode"}
        if component == "DMDReducer":
            allowed_modes = {"predict", "reconstruct", "frequencies", "growth_rates"}
        if component == "RBFLifter":
            allowed_modes = {"forward", "lift", "lift_channels"}
        if component in ("KrylovReducer", "BalancedTruncationReducer"):
            allowed_modes = {"reduce", "transfer_function"}
        if component == "PODProjection":
            allowed_modes = {"project", "encode", "decode", "derivative", "output", "step", "rollout"}
        if component == "PODIdentification":
            allowed_modes = {"identify", "rollout"}
        if mode not in allowed_modes:
            raise ShapeError("调用模式与组件不匹配；此组件支持：" + "/".join(sorted(allowed_modes)) + "。", "mode")
        if not isinstance(parameters, dict):
            raise ShapeError("parameters必须为结构参数对象。", "parameters")
        dimensions = {} if task_dimensions is None else task_dimensions
        allowed_dimensions = {"batch", "spatial_shape"} if component == "CNNFieldEncoder" else (
            {"batch", "sequence_length"} if mode == "forward" else {"batch"})
        if component == "GNNTopologyModel":
            allowed_dimensions = {"batch", "pod_modes"}
        if component == IMAGE_COMPONENT:
            allowed_dimensions = {"batch"}
        if component == "ModalTruncationCompensator":
            allowed_dimensions = {"batch", "sequence_length", "pod_modes", "features"}
        if component == "SACAgent":
            allowed_dimensions = {"batch", "state_dim", "action_dim"}
        if component in ("PODReducer", "PODDecoder"):
            allowed_dimensions = {"batch", "sequence_length", "features", "fit_samples", "pod_modes"}
        if component == "DMDReducer":
            allowed_dimensions = {"features", "fit_samples", "retained_modes"}
            if mode in {"predict", "reconstruct"}:
                allowed_dimensions.add("prediction_steps")
        if component == "RBFLifter":
            allowed_dimensions = {"batch", "sequence_length", "source_points", "target_points", "coordinate_dim", "fit_samples"}
            if mode == "lift_channels":
                allowed_dimensions.add("channels")
        if component in ("KrylovReducer", "BalancedTruncationReducer"):
            allowed_dimensions = {"states", "inputs", "outputs", "reduced_order"}
            if mode == "transfer_function":
                allowed_dimensions.add("frequency_points")
        if component == "PODProjection":
            allowed_dimensions = {"states", "pod_modes", "inputs", "outputs"}
            if mode == "rollout":
                allowed_dimensions.add("trajectory_steps")
            elif mode != "project":
                allowed_dimensions.add("batch")
        if component == "PODIdentification":
            allowed_dimensions = {"states", "pod_modes", "inputs", "outputs",
                                  "training_trajectory_steps" if mode == "identify" else "trajectory_steps"}
        if not isinstance(dimensions, dict) or set(dimensions) - allowed_dimensions:
            raise ShapeError("任务维度与组件/调用模式不匹配。", "task_dimensions")
        payload = copy.deepcopy({"component": component, "parameters": parameters, "task_dimensions": dimensions, "mode": mode})
        if component == "CNNFieldEncoder":
            inferred = _cnn(payload["parameters"], payload["task_dimensions"])
        elif component == IMAGE_COMPONENT:
            inferred = infer_image_shapes(payload["parameters"], payload["task_dimensions"])
        elif component == "LSTMBlackbox":
            inferred = _lstm(payload["parameters"], payload["task_dimensions"], mode)
        elif component == "TransformerAnomalyDetector":
            inferred = _transformer(payload["parameters"], payload["task_dimensions"])
        elif component == "GNNTopologyModel":
            inferred = _gnn(payload["parameters"], payload["task_dimensions"])
        elif component == "SACAgent":
            inferred = _sac(payload["parameters"], payload["task_dimensions"], mode)
        elif component in ("PODReducer", "PODDecoder"):
            inferred = _pod(component, payload["parameters"], payload["task_dimensions"], mode)
        elif component == "DMDReducer":
            inferred = infer_dmd(payload["parameters"], payload["task_dimensions"], mode)
        elif component in ("KrylovReducer", "BalancedTruncationReducer"):
            inferred = infer_rom(component, payload["parameters"], payload["task_dimensions"], mode)
        elif component == "ModalTruncationCompensator":
            inferred = infer_modal(payload["parameters"], payload["task_dimensions"])
        elif component == "PODProjection":
            inferred = infer_projection(payload["parameters"], payload["task_dimensions"], mode)
        elif component == "PODIdentification":
            inferred = infer_identification(payload["parameters"], payload["task_dimensions"], mode)
        else:
            inferred = infer_rbf(payload["parameters"], payload["task_dimensions"], mode)
        result.update(inferred)
        result.update(valid=True, shape_status=inferred.get("shape_status", "symbolic" if result["symbols"] else "exact"))
        result["request_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                                           separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    except ShapeError as exc:
        result["error_items"] = [{"code": exc.code, "description_zh": str(exc), "field": exc.field}]
    return result
