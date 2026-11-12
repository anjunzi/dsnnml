"""Exact standard-ONNX -> existing controlled CNN weights, for isolated workers.

No arbitrary converter, forward execution, training or publication. The caller
supplies a pinned target definition and explicit variable/axis semantics.
Mapping is not initial-equivalence proof or training admission.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

from dsnnml.training.onnx_import import OnnxImportError, inspect_model_bytes

MAPPING_CONTRACT = "onnx-controlled-cnn-v1"


def _require(condition, description):
    if not condition:
        raise OnnxImportError("ONNX_CNN_MAPPING_UNSUPPORTED", description)


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def mapped_state_digest(state):
    """Stable CPU tensor identity, independent of pickle/container metadata."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes(order="C"))
    return digest.hexdigest()


def map_cnn_weights(raw, target, *, normalization_wrapper=False, flattened_input=False):
    """Return evidence and owned raw CNN state; never a permit.

    Explicit internal opt-in accepts only (x-mean)/scale -> CNN -> y*scale+mean.
    Constants are reported separately, never folded into weights or refitted.
    Flat input is a separate explicit contract; public registration retains its
    existing grid-only contracts until the downstream chain is verified.
    """
    import numpy as np
    import onnx
    import torch
    from onnx import helper, numpy_helper

    from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
    from dsnnml.domain.cnn_geometry import (
        AXIS_FIELDS,
        kernel_shape,
        spatial_dimension,
        spatial_shape,
    )
    from dsnnml.models.cnn_designed import build_cnn_model

    _require(type(normalization_wrapper) is bool, "归一化包装选择须为显式布尔值。")
    _require(type(flattened_input) is bool and (not flattened_input or normalization_wrapper),
             "展平输入须为显式布尔选择且同时选择固定源统计，不推断输入布局。")
    inspection = inspect_model_bytes(raw)
    try:
        _require(isinstance(target, dict), "映射目标须为结构参数对象。")
        target = copy.deepcopy(target)
        dimension = spatial_dimension(target)
        _require(set(target) == {"component_definition", "input_variables", "output_variables", *AXIS_FIELDS[dimension]},
                 "映射目标须仅包含固定组件定义、变量语义和空间轴，训练参数另行指定。")
        definition = validate_cnn_design_parameters(target)
        _require(definition is not None, "映射须指定已校验的自定义CNN定义，不能猜测目标架构。")
        for name in ("input_variables", "output_variables"):
            _require(all(v == v.strip() for v in target[name]) and len(set(target[name])) == len(target[name]),
                     "目标变量名须唯一且无首尾空白。")
        shape = spatial_shape(target)
    except (TypeError, KeyError, ValueError) as exc:
        if isinstance(exc, OnnxImportError):
            raise
        raise OnnxImportError("ONNX_CNN_TARGET_INVALID", "目标CNN结构、摘要、变量或空间轴无效。") from exc
    target["component_definition"] = definition
    architecture = definition["architecture"]
    _require(architecture["head"]["dropout"] == 0, "首版不从推理图推断训练Dropout，目标dropout须为0。")
    _require(len(inspection["inputs"]) == len(inspection["outputs"]) == 1,
             "CNN映射要求一个网格输入和一个回归输出。")
    input_spec, output_spec = inspection["inputs"][0], inspection["outputs"][0]
    grid_shape = [len(target["input_variables"]), *shape]
    expected_input = [math.prod(grid_shape)] if flattened_input else grid_shape
    _require(input_spec["shape"][1:] == expected_input
             and output_spec["shape"][1:] == [len(target["output_variables"])]
             and input_spec["shape"][0] == output_spec["shape"][0],
             "ONNX接口须与显式选择的网格/展平布局及回归维度一致，不猜测布局或归一化。")
    proto = onnx.ModelProto()
    proto.ParseFromString(raw)
    initializers = {t.name: t for t in proto.graph.initializer}
    aliases, alias_used, nodes = {}, set(), []
    for node in proto.graph.node:
        if node.op_type == "Identity":
            _require(not node.attribute and len(node.input) == len(node.output) == 1,
                     "Identity别名必须是一入一出且无属性。")
            aliases[node.output[0]] = node.input[0]
        else:
            nodes.append(node)
    def resolve(name):
        while name in aliases:
            alias_used.add(name)
            name = aliases[name]
        return name
    with torch.random.fork_rng(devices=[]):
        reference = build_cnn_model(target).state_dict()
    mapped, bindings, used = {}, [], set()
    position, current = 0, resolve(input_spec["name"])

    def take(operator, inputs, defaults):
        nonlocal position, current
        _require(position < len(nodes), "ONNX层数少于目标架构。")
        node = nodes[position]
        _require(node.op_type == operator and len(node.input) == inputs and len(node.output) == 1
                 and resolve(node.input[0]) == current, "ONNX层序、连接或端口与目标CNN不一致。")
        actual = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        _require(set(actual) <= set(defaults), "ONNX节点包含未批准的架构属性。")
        position += 1
        current = node.output[0]
        return node, {**defaults, **actual}

    def weight(name, destination, transpose=False):
        source = resolve(name)
        _require(source in initializers, "权重须为内嵌初始化张量或其Identity别名。")
        tensor = initializers[source]
        _require(tensor.data_type == onnx.TensorProto.FLOAT, "CNN权重须为float32。")
        values = numpy_helper.to_array(tensor)
        if transpose:
            _require(values.ndim == 2, "仅二维Gemm权重可转置。")
            values = values.T
        _require(destination in reference and tuple(values.shape) == tuple(reference[destination].shape),
                 "ONNX权重形状与目标层不一致。")
        mapped[destination] = torch.from_numpy(np.array(values, dtype=np.float32, copy=True, order="C"))
        _require(not destination.endswith("running_var") or bool((mapped[destination] >= 0).all()),
                 "BatchNorm运行方差不能为负。")
        used.add(source)
        bindings.append({"target": destination, "source_initializer": source,
                         "source_shape": list(tensor.dims), "target_shape": list(values.shape),
                         "transform": "transpose_2d" if transpose else "identity"})

    normalization = {"policy": "fixed_source_constants", "bindings": []}

    def constant_step(operator, name, expected_shape):
        node, _ = take(operator, 2, {})
        source = resolve(node.input[1])
        _require(source in initializers, "归一化常量须为内嵌初始化张量或其Identity别名。")
        tensor = initializers[source]
        _require(tensor.data_type == onnx.TensorProto.FLOAT and list(tensor.dims) == expected_shape,
                 "归一化常量须为float32及严格的逐通道/逐输出形状，不猜测广播。")
        values = numpy_helper.to_array(tensor)
        _require(bool(np.isfinite(values).all()) and (not name.endswith("scale") or bool((values > 0).all())),
                 "归一化统计须有限，scale须严格为正。")
        normalization[name] = values.reshape(-1).tolist()
        normalization["bindings"].append({"name": name, "source_initializer": source,
                                           "source_shape": list(tensor.dims), "operator": operator})
        used.add(source)

    if flattened_input:
        shape_constant = None
        if nodes and nodes[0].op_type == "Constant":
            node = nodes[0]
            _require(not node.input and len(node.output) == 1 and len(node.attribute) == 1
                     and node.attribute[0].name == "value" and node.attribute[0].type == onnx.AttributeProto.TENSOR,
                     "Reshape形状仅允许单个内嵌张量Constant，不接受计算或其它属性。")
            shape_constant = (node.output[0], node.attribute[0].t)
            position += 1
        node, attrs = take("Reshape", 2, {"allowzero": 0})
        source = resolve(node.input[1])
        _require(attrs["allowzero"] == 0, "展平输入仅允许allowzero=0的固定形状Reshape。")
        if shape_constant is not None:
            _require(shape_constant[0] == source, "形状Constant必须被唯一前置Reshape实际使用。")
            tensor = shape_constant[1]
            source_type = "constant"
        else:
            _require(source in initializers, "Reshape形状须为内嵌INT64常量，不能由输入动态计算。")
            tensor = initializers[source]
            used.add(source)
            source_type = "initializer"
        _require(tensor.data_type == onnx.TensorProto.INT64 and list(tensor.dims) == [dimension + 2],
                 "Reshape形状须为一维INT64，依次为批维、通道、各空间轴。")
        reshape_shape = numpy_helper.to_array(tensor).tolist()
        _require(reshape_shape == [-1, *grid_shape],
                 "Reshape必须精确为[-1,C,空间轴]；不接受仅元素数相等、零维复制或交换轴。")
        input_layout = {"policy": "flat_channel_first_c_order", "flat_width": math.prod(grid_shape),
                        "grid_shape": grid_shape, "reshape_shape": reshape_shape,
                        "shape_source": source, "shape_source_type": source_type, "allowzero": 0}

    if normalization_wrapper:
        broadcast = [1, len(target["input_variables"]), *([1] * dimension)]
        constant_step("Sub", "input_mean", broadcast)
        constant_step("Div", "input_scale", broadcast)
    module = 0
    for block in architecture["blocks"]:
        kernel = list(kernel_shape(block["kernel_size"], dimension))
        defaults = dict(auto_pad=b"NOTSET", dilations=[1] * dimension, group=1,
                        kernel_shape=kernel, pads=[k // 2 for k in kernel] * 2, strides=[1] * dimension)
        node, attrs = take("Conv", 3, defaults)
        # Absent pads in ONNX means zero, not the target's same padding.
        if not any(a.name == "pads" for a in node.attribute):
            attrs["pads"] = [0] * (2 * dimension)
        _require(attrs == defaults, "仅接受与目标相同的奇数卷积核、stride=1、group=1及显式same padding。")
        weight(node.input[1], f"conv.{module}.weight")
        weight(node.input[2], f"conv.{module}.bias")
        module += 1
        if block["batch_norm"]:
            node, attrs = take("BatchNormalization", 5, dict(epsilon=1e-5, momentum=.9, training_mode=0))
            _require(abs(attrs["epsilon"] - 1e-5) < 1e-10 and abs(attrs["momentum"] - .9) < 1e-7
                     and attrs["training_mode"] == 0, "BatchNorm须匹配PyTorch默认推理统计和epsilon。")
            for name, source in zip(("weight", "bias", "running_mean", "running_var"), node.input[1:]):
                weight(source, f"conv.{module}.{name}")
            key = f"conv.{module}.num_batches_tracked"
            mapped[key] = torch.zeros_like(reference[key])
            bindings.append({"target": key, "source_initializer": None, "transform": "new_zero_counter",
                             "source_shape": None, "target_shape": []})
            module += 1
        take({"relu": "Relu", "tanh": "Tanh"}[block["activation"]], 1, {})
        module += 1
    take({"avg": "GlobalAveragePool", "max": "GlobalMaxPool"}[architecture["global_pool"]], 1, {})
    _, attrs = take("Flatten", 1, {"axis": 1})
    _require(attrs["axis"] == 1, "CNN仅允许从通道维开始展平。")
    head = architecture["head"]
    for index in range(len(head["hidden_dims"]) + 1):
        node, attrs = take("Gemm", 3, dict(alpha=1., beta=1., transA=0, transB=0))
        _require(attrs["alpha"] == attrs["beta"] == 1 and attrs["transA"] == 0 and attrs["transB"] in (0, 1),
                 "Gemm仅支持无缩放、输入不转置及固定二维权重。")
        weight(node.input[1], f"head.{index * 2}.weight", transpose=attrs["transB"] == 0)
        weight(node.input[2], f"head.{index * 2}.bias")
        if index < len(head["hidden_dims"]):
            take({"relu": "Relu", "tanh": "Tanh"}[head["activation"]], 1, {})
    if normalization_wrapper:
        constant_step("Mul", "output_scale", [len(target["output_variables"])])
        constant_step("Add", "output_mean", [len(target["output_variables"])])
    _require(position == len(nodes) and resolve(output_spec["name"]) == current
             and used == set(initializers) and alias_used == set(aliases),
             "存在未映射节点、别名、初始化张量或不一致输出，不能忽略。")
    _require(set(mapped) == set(reference), "映射未完整覆盖目标状态。")
    implementation = [Path(__file__), Path(__file__).parents[1] / "models/cnn_designed.py",
                      Path(__file__).parents[1] / "domain/cnn_architecture.py",
                      Path(__file__).parents[1] / "domain/cnn_geometry.py"]
    identity = {"contract": MAPPING_CONTRACT, "source_sha256": inspection["source_sha256"],
                "implementation": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in implementation},
                "target": target, "bindings": bindings, "mapped_state_sha256": mapped_state_digest(mapped)}
    if normalization_wrapper:
        identity.update(contract="onnx-controlled-cnn-normalized-v1", normalization=normalization)
    if flattened_input:
        identity.update(contract="onnx-controlled-cnn-flat-normalized-v1", input_layout=input_layout)
    return {**identity, "mapping_sha256": _digest(identity), "mapping_status": "verified", "training_ready": False,
            "description_zh": "仅证明受控结构和完整权重映射；新建BatchNorm计数，不继承优化器或随机状态。",
            "pending_checks": ["initial_equivalence", "isolated_training_probe", "discard_probe_updates",
                               "data_semantics", "training_admission"]}, mapped
