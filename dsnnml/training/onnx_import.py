"""Bounded, non-executing ONNX import inspection, not a trainability permit.

Only a conservative standard feed-forward inventory is accepted here. An
approved architecture mapper and numerical/probe gates must follow separately.
Call on untrusted models inside a timed isolated worker, never an HTTP thread.
"""

import hashlib
import math
from collections import Counter
from pathlib import Path

MAX_MODEL_BYTES = 32 * 1024 * 1024
MAX_TENSOR_BYTES = 32 * 1024 * 1024
MAX_ELEMENTS = 8 * 1024 * 1024
MAX_NODES = 1024
MAX_TENSORS = 2048
MAX_RANK = 8
ALLOWED_OPERATORS = frozenset({
    "Identity", "Conv", "Relu", "Tanh", "Sigmoid", "MaxPool", "AveragePool", "GlobalAveragePool",
    "GlobalMaxPool", "Flatten", "Gemm", "MatMul", "Add", "Sub", "Mul", "Div", "Reshape",
    "Transpose", "Constant", "Concat", "Shape", "Gather", "Unsqueeze", "Squeeze", "ReduceMean",
    "Cast", "BatchNormalization",
})


class OnnxImportError(ValueError):
    """Stable code + Chinese message, without filesystem details."""

    def __init__(self, code, description_zh):
        super().__init__(description_zh)
        self.code = code
        self.description_zh = description_zh


def _require(condition, code, description):
    if not condition:
        raise OnnxImportError(code, description)


def read_model_bytes(path):
    """Local materialized single file only; never follow model external data."""
    path = Path(path).absolute()
    try:
        _require(path.resolve(strict=True) == path and path.is_file(), "ONNX_SOURCE_INVALID",
                 "ONNX来源必须是无重定向的本地普通文件。")
        _require(0 < path.stat().st_size <= MAX_MODEL_BYTES, "ONNX_BYTE_LIMIT", "ONNX文件超过32MiB或为空。")
        with path.open("rb") as stream:
            raw = stream.read(MAX_MODEL_BYTES + 1)
        _require(0 < len(raw) <= MAX_MODEL_BYTES, "ONNX_BYTE_LIMIT", "ONNX文件超过32MiB或为空。")
        return raw
    except OSError as exc:
        raise OnnxImportError("ONNX_SOURCE_UNREADABLE", "无法读取本地ONNX文件。") from exc


def _name(value):
    _require(isinstance(value, str) and 0 < len(value.encode("utf-8")) <= 256
             and not any(ord(c) < 32 for c in value), "ONNX_NAME_INVALID", "图值名称必须非空、有界且不含控制字符。")
    return value


def _tensor(tensor):
    import numpy as np
    import onnx

    if tensor.name:
        _name(tensor.name)
    _require(not tensor.external_data and tensor.data_location == onnx.TensorProto.DEFAULT,
             "ONNX_EXTERNAL_DATA_FORBIDDEN", "训练导入不读取ONNX外部数据引用。")
    _require(not tensor.HasField("segment"), "ONNX_TENSOR_UNSUPPORTED", "不支持分段张量。")
    types = {onnx.TensorProto.FLOAT: (4, "float_data", "<f4", "float32"),
             onnx.TensorProto.INT64: (8, "int64_data", "<i8", "int64")}
    _require(tensor.data_type in types, "ONNX_TENSOR_UNSUPPORTED", "首版解析仅接受float32和int64张量。")
    dims = list(tensor.dims)
    _require(len(dims) <= MAX_RANK and all(0 < d <= MAX_ELEMENTS for d in dims),
             "ONNX_TENSOR_LIMIT", "张量维度或秩超出解析范围。")
    count = math.prod(dims)
    width, field, dtype, name = types[tensor.data_type]
    _require(count <= MAX_ELEMENTS and count * width <= MAX_TENSOR_BYTES,
             "ONNX_TENSOR_LIMIT", "张量声明大小超过解析上限。")
    fields = ("float_data", "int32_data", "string_data", "int64_data", "double_data", "uint64_data")
    present = [key for key in fields if len(getattr(tensor, key))]
    if tensor.HasField("raw_data"):
        _require(not present and len(tensor.raw_data) == count * width,
                 "ONNX_TENSOR_DATA_INVALID", "张量字节长度或存储字段不一致。")
        values = np.frombuffer(tensor.raw_data, dtype=dtype)
    else:
        _require(present == [field] and len(getattr(tensor, field)) == count,
                 "ONNX_TENSOR_DATA_INVALID", "张量元素数量或存储字段不一致。")
        values = np.asarray(getattr(tensor, field), dtype=dtype)
    _require(bool(np.isfinite(values).all()), "ONNX_NONFINITE", "张量包含NaN或无穷值。")
    return {"name": tensor.name, "dtype": name, "shape": dims, "elements": count,
            "declared_bytes": count * width,
            "tensor_sha256": hashlib.sha256(tensor.SerializeToString(deterministic=True)).hexdigest()}


def _value(value):
    import onnx

    name = _name(value.name)
    _require(value.type.WhichOneof("value") == "tensor_type", "ONNX_INTERFACE_UNSUPPORTED",
             "模型输入输出必须是普通张量，不接受序列、映射或可选类型。")
    tensor = value.type.tensor_type
    _require(tensor.elem_type == onnx.TensorProto.FLOAT and tensor.HasField("shape"),
             "ONNX_INTERFACE_UNSUPPORTED", "模型输入输出须为具有形状声明的float32张量。")
    dims = tensor.shape.dim
    _require(1 <= len(dims) <= MAX_RANK, "ONNX_INTERFACE_UNSUPPORTED", "输入输出秩须在1到8之间。")
    shape, count = [], 1
    for index, dim in enumerate(dims):
        which = dim.WhichOneof("value")
        if which == "dim_param" and index == 0:
            shape.append(_name(dim.dim_param))
        else:
            _require(which == "dim_value" and 0 < dim.dim_value <= MAX_ELEMENTS,
                     "ONNX_INTERFACE_UNSUPPORTED", "仅首个批维可符号化，其余维度须为正整数。")
            count *= dim.dim_value
            shape.append(dim.dim_value)
        _require(count <= MAX_ELEMENTS, "ONNX_TENSOR_LIMIT", "输入输出每批声明大小超过上限。")
    return {"name": name, "dtype": "float32", "shape": shape}


def inspect_model_bytes(raw):
    """Return structural evidence; no graph execution, shape inference or tensors in output."""
    import onnx
    from google.protobuf.message import DecodeError

    _require(type(raw) is bytes and 0 < len(raw) <= MAX_MODEL_BYTES,
             "ONNX_BYTE_LIMIT", "必须提供不超过32MiB的非空ONNX字节。")
    model = onnx.ModelProto()
    try:
        model.ParseFromString(raw)
    except DecodeError as exc:
        raise OnnxImportError("ONNX_PARSE_INVALID", "ONNX序列化内容无效。") from exc
    clean = onnx.ModelProto()
    clean.CopyFrom(model)
    clean.DiscardUnknownFields()
    _require(clean.SerializeToString(deterministic=True) == model.SerializeToString(deterministic=True),
             "ONNX_UNKNOWN_FIELDS", "模型包含当前解析器未知字段。")
    _require(model.HasField("graph") and 7 <= model.ir_version <= 10,
             "ONNX_VERSION_UNSUPPORTED", "首版解析要求主图及IR版本7到10。")
    _require(not model.functions and not model.training_info, "ONNX_EXECUTION_CONTENT_FORBIDDEN",
             "不接受本地函数或ONNX训练图。")
    _require(len(model.opset_import) == 1 and model.opset_import[0].domain in ("", "ai.onnx")
             and 13 <= model.opset_import[0].version <= 17,
             "ONNX_OPSET_UNSUPPORTED", "首版仅接受标准域单opset，版本13到17。")
    graph = model.graph
    _require(not graph.sparse_initializer and not graph.quantization_annotation,
             "ONNX_GRAPH_UNSUPPORTED", "首版不接受稀疏初始化或量化标注。")
    _require(1 <= len(graph.node) <= MAX_NODES and len(graph.initializer) <= MAX_TENSORS
             and len(graph.value_info) <= 4096 and 1 <= len(graph.input) <= 8 and 1 <= len(graph.output) <= 8,
             "ONNX_GRAPH_LIMIT", "图节点、初始化张量或接口数量超过上限。")
    tensors, operators = [], Counter()
    known = set()
    for tensor in graph.initializer:
        name = _name(tensor.name)
        _require(name not in known, "ONNX_GRAPH_INVALID", "初始化张量名称重复。")
        known.add(name)
        tensors.append(_tensor(tensor))
    inputs, outputs = [_value(v) for v in graph.input], [_value(v) for v in graph.output]
    for value in inputs:
        _require(value["name"] not in known, "ONNX_GRAPH_INVALID", "输入不能重名或覆盖初始化权重。")
        known.add(value["name"])
    for node in graph.node:
        _require(node.domain in ("", "ai.onnx") and node.op_type in ALLOWED_OPERATORS,
                 "ONNX_OPERATOR_UNSUPPORTED", "节点不属于首版受控标准算子清单。")
        _require(len(node.input) <= 32 and 1 <= len(node.output) <= 32 and len(node.attribute) <= 32,
                 "ONNX_GRAPH_LIMIT", "节点端口或属性数量超过上限。")
        _require(all(not name or name in known for name in node.input),
                 "ONNX_GRAPH_INVALID", "节点引用未定义值或图未按拓扑排序。")
        attributes = set()
        for attribute in node.attribute:
            _require(attribute.name not in attributes and not attribute.ref_attr_name,
                     "ONNX_ATTRIBUTE_INVALID", "属性重复或包含函数属性引用。")
            attributes.add(attribute.name)
            _require(attribute.type in (onnx.AttributeProto.FLOAT, onnx.AttributeProto.INT,
                onnx.AttributeProto.STRING, onnx.AttributeProto.FLOATS, onnx.AttributeProto.INTS,
                onnx.AttributeProto.STRINGS, onnx.AttributeProto.TENSOR),
                "ONNX_ATTRIBUTE_UNSUPPORTED", "不接受嵌套图、稀疏张量或类型属性。")
            # Inspect payload fields too, not just a possibly misleading type tag.
            _require(not attribute.HasField("g") and not attribute.graphs and not attribute.tensors
                     and not attribute.HasField("sparse_tensor") and not attribute.sparse_tensors,
                     "ONNX_ATTRIBUTE_UNSUPPORTED", "属性包含未批准的嵌套内容。")
            payload_field = {onnx.AttributeProto.FLOAT: "f", onnx.AttributeProto.INT: "i",
                onnx.AttributeProto.STRING: "s", onnx.AttributeProto.FLOATS: "floats",
                onnx.AttributeProto.INTS: "ints", onnx.AttributeProto.STRINGS: "strings",
                onnx.AttributeProto.TENSOR: "t"}[attribute.type]
            _require(all(field.name in {"name", "type", "doc_string", payload_field}
                         for field, _ in attribute.ListFields()),
                     "ONNX_ATTRIBUTE_INVALID", "属性类型与实际存储字段不一致。")
            if attribute.HasField("t"):
                tensors.append(_tensor(attribute.t))
            _require(len(attribute.ints) <= 1024 and len(attribute.floats) <= 1024
                     and len(attribute.strings) <= 1024 and len(attribute.s) <= 65536
                     and all(len(s) <= 65536 for s in attribute.strings),
                     "ONNX_ATTRIBUTE_LIMIT", "属性长度超过解析上限。")
            _require(math.isfinite(attribute.f) and all(math.isfinite(v) for v in attribute.floats),
                     "ONNX_NONFINITE", "属性包含非有限数值。")
        for name in node.output:
            if name:
                _name(name)
                _require(name not in known, "ONNX_GRAPH_INVALID", "图值重复定义。")
                known.add(name)
        operators[node.op_type] += 1
    _require(len(tensors) <= MAX_TENSORS and sum(t["declared_bytes"] for t in tensors) <= MAX_TENSOR_BYTES,
             "ONNX_TENSOR_LIMIT", "图内张量累计大小超过32MiB。")
    _require(len({v["name"] for v in outputs}) == len(outputs) and all(v["name"] in known for v in outputs),
             "ONNX_GRAPH_INVALID", "输出重复或引用未定义图值。")
    try:
        onnx.checker.check_model(model, full_check=False)
    except onnx.checker.ValidationError as exc:
        raise OnnxImportError("ONNX_GRAPH_INVALID", "ONNX标准结构检查未通过。") from exc
    return {"schema_version": "1.0", "inspection_contract": "onnx-import-structure-v1",
            "source_sha256": hashlib.sha256(raw).hexdigest(), "source_size_bytes": len(raw),
            "graph_sha256": hashlib.sha256(graph.SerializeToString(deterministic=True)).hexdigest(),
            "ir_version": model.ir_version, "opset": model.opset_import[0].version,
            "node_count": len(graph.node), "operators": dict(sorted(operators.items())),
            "inputs": inputs, "outputs": outputs, "tensors": tensors,
            "structural_status": "verified", "training_ready": False,
            "pending_checks": ["approved_architecture_mapping", "mapping_identity", "initial_equivalence",
                               "isolated_training_probe", "discard_probe_updates", "training_admission"],
            "description_zh": "仅通过有界结构解析；算子在清单内不代表架构获准或模型可训练。"}
