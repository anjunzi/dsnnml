"""Controlled LSTM definitions; no registration, Torch or execution admission."""

import copy
import hashlib
import json
import math
import re

MAX_PARAMETERS = 5_000_000


def _field(text, **schema):
    return dict(schema, description=text, description_zh=text)


def lstm_definition_schema():
    """Return a fresh schema; dimensions come from future task variable bindings."""
    properties = {
        "schema_version": _field("组件定义合同版本。", type="string", const="1.0"),
        "component_id": _field("外部组件库分配的新身份，不能覆盖预置组件。", type="string",
                               pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
        "component_version": _field("外部维护的不可变版本。", type="string",
                                    pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "display_name": _field("组件名称，不得仅空白。", type="string", minLength=1,
                               maxLength=128, pattern=r"\S"),
        "base_component": _field("执行器类型，不是新组件身份。", type="string", const="LSTMBlackbox"),
        "architecture": _field("单向逐层LSTM，每层后Dropout，最终Linear；无注意力。",
            type="object", additionalProperties=False,
            required=["contract", "hidden_dims", "dropout"], properties={
                "contract": _field("受控内部结构版本。", type="string", const="lstm-stacked-v1"),
                "hidden_dims": _field("依执行顺序设置1到8层宽度，不要求递增或递减。",
                    type="array", minItems=1, maxItems=8,
                    items=_field("单层隐状态宽度。", type="integer", minimum=1, maximum=1024)),
                "dropout": _field("训练时每层LSTM输出后的丢弃概率，包括最后一层。",
                    type="number", minimum=0, maximum=0.8),
            }),
        "definition_sha256": _field("规范化定义摘要，不是权重摘要、签名或保存凭据。",
                                    type="string", pattern="^[0-9a-f]{64}$"),
    }
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


def validate_lstm_definition(raw, *, require_digest=True):
    """Validate draft/pinned JSON and return an owned canonical definition.

    Draft mode computes a missing digest but never silently fixes a supplied digest.
    This function does not authorize production training or persist a component.
    """
    required = set(lstm_definition_schema()["required"])
    if not require_digest:
        required.remove("definition_sha256")
    if not isinstance(raw, dict) or not required <= set(raw) or set(raw) - required - {"definition_sha256"}:
        raise ValueError("component_definition requires exact supported fields")
    if raw["schema_version"] != "1.0" or raw["base_component"] != "LSTMBlackbox":
        raise ValueError("only LSTMBlackbox definition schema 1.0 is supported")
    for name, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                          ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[name], str) or not re.fullmatch(pattern, raw[name]):
            raise ValueError("invalid " + name)
    name = raw["display_name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 128:
        raise ValueError("invalid display_name")
    architecture = raw["architecture"]
    if not isinstance(architecture, dict) or set(architecture) != {"contract", "hidden_dims", "dropout"}:
        raise ValueError("architecture requires contract, hidden_dims, dropout only")
    if architecture["contract"] != "lstm-stacked-v1":
        raise ValueError("unsupported LSTM architecture contract")
    widths = architecture["hidden_dims"]
    if not isinstance(widths, list) or not 1 <= len(widths) <= 8 or any(
        type(width) is not int or not 1 <= width <= 1024 for width in widths
    ):
        raise ValueError("hidden_dims requires 1..8 integer widths in [1,1024]")
    rate = architecture["dropout"]
    if type(rate) not in (int, float) or not 0 <= rate <= 0.8 or not math.isfinite(rate):
        raise ValueError("dropout must be finite in [0,0.8]")
    definition = copy.deepcopy({k: v for k, v in raw.items() if k != "definition_sha256"})
    definition["architecture"]["dropout"] = float(rate)
    try:
        encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("definition requires valid UTF-8 text") from exc
    digest = hashlib.sha256(encoded).hexdigest()
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("definition_sha256 mismatch")
    definition["definition_sha256"] = digest
    return definition


def lstm_architecture_plan(definition, input_dim, output_dim):
    """Bind dimensions without constructing tensors; enforce a parameter budget.

    Counts two bias vectors per LSTM layer and final Linear bias, not buffers.
    This is not an activation-memory or production-capacity guarantee.
    """
    pinned = validate_lstm_definition(definition)
    plan = lstm_parameter_plan(pinned["architecture"]["hidden_dims"], input_dim, output_dim)
    return dict(plan, definition=pinned, production_training_supported=True)


def lstm_parameter_plan(hidden_dims, input_dim, output_dim):
    """Shared bounded arithmetic for built-in and pinned LSTM; not admission."""
    if (not isinstance(hidden_dims, list) or not 1 <= len(hidden_dims) <= 8
            or any(type(width) is not int or not 1 <= width <= 1024 for width in hidden_dims)):
        raise ValueError("hidden_dims requires 1..8 integer widths in [1,1024]")
    for value in (input_dim, output_dim):
        if type(value) is not int or not 1 <= value <= 4096:
            raise ValueError("input/output dimensions must be integers in [1,4096]")
    previous, total, layers = input_dim, 0, []
    for index, width in enumerate(hidden_dims):
        count = 4 * width * (previous + width + 2)
        total += count
        layers.append({"module": "lstm_layers." + str(index), "input_dim": previous,
                       "hidden_dim": width, "parameter_count": count})
        previous = width
    projection = previous * output_dim + output_dim
    total += projection
    if total > MAX_PARAMETERS:
        raise ValueError("LSTM parameter budget exceeds 5000000")
    return {"layers": layers, "output_projection_parameters": projection, "parameter_count": total}


def lstm_shape_parameter_plan(hidden_dims, input_dim, output_dim):
    """Internal composition binding; unknown fitted rank is never a guessed width.

    The concrete planner still owns validation/counting. A minimum-width plan
    checks the known lower bound; actual fitted dimensions must be revalidated.
    """
    plan = lstm_parameter_plan(hidden_dims, 1 if input_dim == "R" else input_dim,
                               1 if output_dim == "R" else output_dim)
    if input_dim == "R":
        plan["layers"][0].update(input_dim="R", parameter_count=None)
    if output_dim == "R":
        plan["output_projection_parameters"] = None
    if input_dim == "R" or output_dim == "R":
        plan["parameter_count"] = None
    return plan


def lstm_definition_for_parameters(parameters):
    """Validate sole structure authority and bind physical variable dimensions."""
    if any(name in parameters for name in ("hidden_dims", "dropout", "attention_heads", "hpo")):
        raise ValueError("custom LSTM cannot combine component_definition with hidden_dims/dropout/attention_heads/hpo")
    for name in ("input_variables", "output_variables"):
        values = parameters.get(name)
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len({value.strip() for value in values}) != len(values)):
            raise ValueError("custom LSTM requires unique nonempty " + name)
    return lstm_architecture_plan(parameters["component_definition"],
        len(parameters["input_variables"]), len(parameters["output_variables"]))["definition"]
