"""Controlled offline Transformer definitions and pure bounded shape planning."""

import copy
import hashlib
import json
import math
import re

MAX_PARAMETERS = 5_000_000
MAX_ATTENTION_SCORES = 16_777_216
STRUCTURAL_FIELDS = ("d_model", "n_heads", "n_layers", "ffn_dim", "max_len", "dropout")
LIMITS = {"d_model": (1, 512), "n_heads": (1, 16), "n_layers": (1, 8),
          "ffn_dim": (1, 2048), "max_len": (2, 4096)}


def _field(text, **schema):
    return dict(schema, description=text, description_zh=text)


def transformer_definition_schema():
    descriptions = {"d_model": "编码宽度，必须能被头数整除。", "n_heads": "双向自注意力头数。",
        "n_layers": "相同配置编码层的堆叠数量。", "ffn_dim": "每层GELU前馈网络隐藏宽度。",
        "max_len": "固定正弦及可学习位置编码长度，任务窗口不得超过该长度。"}
    structure = {name: _field(descriptions[name], type="integer", minimum=low, maximum=high)
                 for name, (low, high) in LIMITS.items()}
    structure.update(contract=_field("固定Pre-LN/GELU/双通道位置编码、非因果整窗重构。",
                                    type="string", const="transformer-reconstruction-v1"),
                     dropout=_field("注意力及前馈残差路径使用的丢弃概率。", type="number", minimum=0, maximum=0.8))
    properties = {
        "schema_version": _field("定义版本。", type="string", const="1.0"),
        "component_id": _field("外部组件库新身份。", type="string", pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
        "component_version": _field("不可变组件版本。", type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "display_name": _field("非空白显示名称。", type="string", minLength=1, maxLength=128, pattern=r"\S"),
        "base_component": _field("执行器类型，不是业务组件身份。", type="string", const="TransformerAnomalyDetector"),
        "architecture": _field("整窗重构结构；不是因果预测或任意Transformer。", type="object",
            additionalProperties=False, required=list(structure), properties=structure),
        "definition_sha256": _field("规范化定义摘要，不是签名或权重摘要。", type="string", pattern="^[0-9a-f]{64}$"),
    }
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def validate_transformer_definition(raw, *, require_digest=True):
    keys = set(transformer_definition_schema()["required"])
    if not require_digest:
        keys.remove("definition_sha256")
    if not isinstance(raw, dict) or not keys <= set(raw) or set(raw) - keys - {"definition_sha256"}:
        raise ValueError("Transformer definition requires exact supported fields")
    if raw["schema_version"] != "1.0" or raw["base_component"] != "TransformerAnomalyDetector":
        raise ValueError("unsupported Transformer definition type/version")
    for name, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                          ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[name], str) or not re.fullmatch(pattern, raw[name]):
            raise ValueError("invalid " + name)
    if not isinstance(raw["display_name"], str) or not raw["display_name"].strip() or len(raw["display_name"]) > 128:
        raise ValueError("invalid display_name")
    validate_transformer_architecture(raw["architecture"])
    definition = copy.deepcopy({k: v for k, v in raw.items() if k != "definition_sha256"})
    definition["architecture"]["dropout"] = float(definition["architecture"]["dropout"])
    try:
        encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("definition requires valid UTF-8") from exc
    digest = hashlib.sha256(encoded).hexdigest()
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("definition_sha256 mismatch")
    definition["definition_sha256"] = digest
    return definition


def validate_transformer_architecture(arch, *, allow_unbound_window=False):
    """Shared structure rules for pinned definitions and static built-in planning."""
    if not isinstance(arch, dict) or set(arch) != set(STRUCTURAL_FIELDS) | {"contract"}:
        raise ValueError("invalid Transformer architecture fields")
    if arch["contract"] != "transformer-reconstruction-v1":
        raise ValueError("unsupported Transformer architecture contract")
    for name, (low, high) in LIMITS.items():
        if name == "max_len" and arch[name] is None and allow_unbound_window:
            continue
        if type(arch[name]) is not int or not low <= arch[name] <= high:
            raise ValueError("invalid architecture." + name)
    if arch["d_model"] % arch["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    rate = arch["dropout"]
    if type(rate) not in (int, float) or not 0 <= rate <= .8 or not math.isfinite(rate):
        raise ValueError("dropout must be finite in [0,0.8]")


def transformer_architecture_plan(definition, n_sensors, seq_len):
    pinned = validate_transformer_definition(definition)
    arch = pinned["architecture"]
    if type(seq_len) is not int or not 2 <= seq_len <= arch["max_len"]:
        raise ValueError("seq_len must be in [2,max_len]")
    return dict(transformer_parameter_plan(arch, n_sensors, seq_len), definition=pinned,
                production_training_supported=True)


def transformer_parameter_plan(arch, n_sensors, seq_len, *, allow_unbound_window=False):
    """Exact parameter arithmetic; None denotes unbound time, never admission."""
    validate_transformer_architecture(arch, allow_unbound_window=allow_unbound_window)
    if type(n_sensors) is not int or not 1 <= n_sensors <= 4096:
        raise ValueError("n_sensors must be in [1,4096]")
    if seq_len is not None and (arch["max_len"] is None or type(seq_len) is not int
                                or not 2 <= seq_len <= arch["max_len"]):
        raise ValueError("seq_len must be in [2,max_len]")
    d, f = arch["d_model"], arch["ffn_dim"]
    per_layer = 4 * d * d + 2 * d * f + 9 * d + f
    base = 2 * n_sensors * d + d + n_sensors + arch["n_layers"] * per_layer
    total = None if arch["max_len"] is None else base + arch["max_len"] * d
    scores = None if seq_len is None else arch["n_heads"] * seq_len * seq_len
    if ((total is not None and total > MAX_PARAMETERS) or base + 2 * d > MAX_PARAMETERS
            or (scores is not None and scores > MAX_ATTENTION_SCORES)):
        raise ValueError("Transformer parameter or per-sample attention budget exceeded")
    return {"parameter_count": total, "encoder_layer_parameters": per_layer,
            "attention_score_elements_per_sample": scores}


def transformer_definition_for_parameters(parameters):
    if any(name in parameters for name in (*STRUCTURAL_FIELDS, "hpo")):
        raise ValueError("custom Transformer cannot combine definition with structural fields/hpo")
    sensors = parameters.get("sensor_variables")
    if (not isinstance(sensors, list) or not sensors
            or any(not isinstance(x, str) or not x.strip() for x in sensors)
            or len({x.strip() for x in sensors}) != len(sensors)):
        raise ValueError("sensor_variables must contain unique nonempty names")
    return transformer_architecture_plan(parameters["component_definition"], len(sensors),
                                         parameters.get("seq_len"))["definition"]
