"""Bounded CNN definitions: pure validation, identity and construction contract.

No registration database, file access, Torch import or arbitrary Python layers.
The external component catalog owns names/versions; orders pin complete definitions.
"""

import copy
import hashlib
import json
import math
import re

from dsnnml.domain.cnn_geometry import ALL_AXES, kernel_shape, spatial_dimension, spatial_shape

MAX_PARAMETERS = 5_000_000


def _field(description, **schema):
    return dict(schema, description=description, description_zh=description)


def cnn_definition_schema():
    def integer(text, maximum):
        return _field(text, type="integer", minimum=1, maximum=maximum)
    activation = _field("激活函数；不支持自定义代码。", type="string", enum=["relu", "tanh"])
    block = {
        "type": "object", "additionalProperties": False,
        "required": ["out_channels", "kernel_size", "batch_norm", "activation"],
        "properties": {
            "out_channels": integer("该卷积块输出通道数。", 512),
            "kernel_size": _field("卷积核尺寸：奇数表示所有空间轴同尺寸，或按L/HW/DHW给出逐轴数组；长度须等于spatial_dimension。stride=1、same padding固定。",
                                  oneOf=[{"type": "integer", "enum": [1, 3, 5, 7]},
                                         {"type": "array", "minItems": 1, "maxItems": 3,
                                          "items": {"type": "integer", "enum": [1, 3, 5, 7]}}]),
            "batch_norm": _field("是否加入与空间维度匹配的BatchNorm1d/2d/3d；内部设置使用PyTorch默认值。", type="boolean"),
            "activation": activation,
        },
    }
    architecture = {
        "type": "object", "additionalProperties": False,
        "required": ["contract", "blocks", "global_pool", "head"],
        "properties": {
            "contract": _field("受控顺序 CNN 架构合同，不是组合图。", type="string", const="cnn-sequential-v1"),
            "spatial_dimension": _field("卷积空间维度：1为Conv1d，2为Conv2d，3为Conv3d；省略保持二维。所有卷积块统一维度。", type="integer", enum=[1, 2, 3], default=2),
            "blocks": _field("按执行顺序配置 1 到 8 个卷积块；空间尺寸保持不变。",
                             type="array", minItems=1, maxItems=8, items=block),
            "global_pool": _field("全局空间池化；输出每个通道的均值或最大值。", type="string", enum=["avg", "max"]),
            "head": _field("池化和展平后的回归头；最后自动添加 K 维无激活 Linear。",
                type="object", additionalProperties=False, required=["hidden_dims", "activation", "dropout"],
                properties={
                    "hidden_dims": _field("0 到 3 个隐藏全连接层宽度；空数组表示直接输出。",
                        type="array", minItems=0, maxItems=3, items=integer("隐藏层宽度。", 1024)),
                    "activation": activation,
                    "dropout": _field("每个隐藏层激活之后的丢弃概率；无隐藏层时必须为 0。",
                                      type="number", minimum=0, maximum=0.8),
                }),
        },
    }
    architecture["allOf"] = []
    for dimension in (1, 2, 3):
        condition = {"required": ["spatial_dimension"], "properties": {"spatial_dimension": {"const": dimension}}}
        if dimension == 2:
            condition = {"anyOf": [condition, {"not": {"required": ["spatial_dimension"]}}]}
        architecture["allOf"].append({"if": condition, "then": {"properties": {"blocks": {"items": {
            "properties": {"kernel_size": {"if": {"type": "array"},
                "then": {"minItems": dimension, "maxItems": dimension}}}}}}}})
    return {
        "type": "object", "additionalProperties": False,
        "required": ["schema_version", "component_id", "component_version", "display_name",
                     "base_component", "architecture", "definition_sha256"],
        "properties": {
            "schema_version": _field("组件定义合同版本。", type="string", const="1.0"),
            "component_id": _field("外部组件库分配的独立身份；不得覆盖预置组件。",
                type="string", pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
            "component_version": _field("外部组件库维护的不可变版本。", type="string",
                pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
            "display_name": _field("新组件中文或自定义显示名；不得只有空白。", type="string", minLength=1, maxLength=128),
            "base_component": _field("算法执行器类型；与新组件的独立身份不同。", type="string", const="CNNFieldEncoder"),
            "architecture": _field("受控内部架构；实际 C、K 从任务变量列表确定。", **architecture),
            "definition_sha256": _field("除本字段外整个定义的规范 JSON SHA-256；不是数字签名或授权证明。",
                type="string", pattern="^[0-9a-f]{64}$"),
        },
    }


def _object(value, keys, path):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(path + " requires exactly: " + ", ".join(keys))


def _integer(value, lower, upper, path):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{path} must be an integer in [{lower},{upper}]")


def validate_cnn_definition(raw, *, require_digest=True):
    """Return an owned, canonical pinned definition; never mutate caller data."""
    keys = ["schema_version", "component_id", "component_version", "display_name", "base_component", "architecture"]
    if isinstance(raw, dict) and "definition_sha256" in raw:
        keys.append("definition_sha256")
    elif require_digest:
        raise ValueError("component_definition.definition_sha256 is required; validate the draft first")
    _object(raw, keys, "component_definition")
    if raw["schema_version"] != "1.0" or raw["base_component"] != "CNNFieldEncoder":
        raise ValueError("only CNNFieldEncoder component definition schema 1.0 is supported")
    for name, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                          ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[name], str) or not re.fullmatch(pattern, raw[name]):
            raise ValueError("invalid component_definition." + name)
    if not isinstance(raw["display_name"], str) or not raw["display_name"].strip() or len(raw["display_name"]) > 128:
        raise ValueError("display_name must contain 1..128 characters, not just whitespace")
    architecture = raw["architecture"]
    _object(architecture, ["contract", "blocks", "global_pool", "head"] +
            (["spatial_dimension"] if "spatial_dimension" in architecture else []), "architecture")
    dimension = spatial_dimension({"component_definition": raw})
    if architecture["contract"] != "cnn-sequential-v1" or architecture["global_pool"] not in ("avg", "max"):
        raise ValueError("unsupported CNN contract or global_pool")
    blocks = architecture["blocks"]
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 8:
        raise ValueError("architecture.blocks must contain 1..8 blocks")
    for index, block in enumerate(blocks):
        path = f"architecture.blocks[{index}]"
        _object(block, ["out_channels", "kernel_size", "batch_norm", "activation"], path)
        _integer(block["out_channels"], 1, 512, path + ".out_channels")
        kernel_shape(block["kernel_size"], dimension)
        if type(block["batch_norm"]) is not bool or block["activation"] not in ("relu", "tanh"):
            raise ValueError(path + " requires boolean batch_norm and relu/tanh activation")
    head = architecture["head"]
    _object(head, ["hidden_dims", "activation", "dropout"], "architecture.head")
    if not isinstance(head["hidden_dims"], list) or len(head["hidden_dims"]) > 3:
        raise ValueError("head.hidden_dims must contain 0..3 widths")
    for width in head["hidden_dims"]:
        _integer(width, 1, 1024, "head.hidden_dims")
    rate = head["dropout"]
    if type(rate) not in (float, int) or not math.isfinite(rate) or not 0 <= rate <= 0.8:
        raise ValueError("head.dropout must be finite and in [0,0.8]")
    if head["activation"] not in ("relu", "tanh") or (not head["hidden_dims"] and rate != 0):
        raise ValueError("head requires relu/tanh activation and zero dropout without hidden layers")
    definition = copy.deepcopy({name: raw[name] for name in keys if name != "definition_sha256"})
    definition["architecture"]["head"]["dropout"] = float(rate)
    digest = hashlib.sha256(json.dumps(definition, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("component_definition digest mismatch; create and validate a new version")
    definition["definition_sha256"] = digest
    # Reject intrinsically excessive designs even before dataset axes are known.
    cnn_parameter_count(definition, 1, 1)
    return definition


def cnn_parameter_count(definition, in_channels, n_outputs):
    _integer(in_channels, 1, MAX_PARAMETERS, "in_channels")
    _integer(n_outputs, 1, MAX_PARAMETERS, "n_outputs")
    architecture = definition["architecture"]
    count, width = 0, in_channels
    for block in architecture["blocks"]:
        out = block["out_channels"]
        count += out * width * math.prod(kernel_shape(block["kernel_size"], spatial_dimension({"component_definition": definition}))) + out
        count += 2 * out if block["batch_norm"] else 0
        width = out
    for out in architecture["head"]["hidden_dims"] + [n_outputs]:
        count += width * out + out
        width = out
    if count > MAX_PARAMETERS:
        raise ValueError("custom CNN exceeds 5000000 trainable parameters; not a memory/RSS guarantee")
    return count


def validate_cnn_design_parameters(parameters):
    """One gate shared by graph readiness and runtime, before constructing Torch."""
    if "component_definition" not in parameters:
        return None
    if any(name in parameters for name in ("channels", "kernel_size")):
        raise ValueError("component_definition cannot be combined with channels or kernel_size")
    for name in ("input_variables", "output_variables"):
        values = parameters.get(name)
        if not isinstance(values, list) or not values or not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("custom CNN requires nonempty variable names: " + name)
    definition = validate_cnn_definition(parameters["component_definition"])
    if ALL_AXES & set(parameters):
        spatial_shape(parameters)
    cnn_parameter_count(definition, len(parameters["input_variables"]), len(parameters["output_variables"]))
    return definition
