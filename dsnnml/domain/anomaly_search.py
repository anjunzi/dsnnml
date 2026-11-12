"""Pure bounded Transformer candidate planning; no model/data or service runtime."""

import copy
import itertools
import json
import math
import random

from dsnnml.domain.anomaly_parameters import resolve_anomaly_parameters
from dsnnml.domain.transformer_architecture import LIMITS, MAX_PARAMETERS, STRUCTURAL_FIELDS


def anomaly_search_schema():
    """Configuration schema; semantic cross-candidate checks use the planner."""
    from dsnnml.domain.transformer_architecture import transformer_definition_schema
    fields = {name: {"type": "integer", "minimum": low, "maximum": high}
              for name, (low, high) in LIMITS.items() if name != "max_len"}
    fields.update(lr={"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                  batch_size={"type": "integer", "minimum": 1, "maximum": 1024},
                  dropout={"type": "number", "minimum": 0, "maximum": .8},
                  component_definition=transformer_definition_schema())
    choices = {name: {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                      "items": schema, "description_zh": "该参数的有限候选值；全部组合须通过实际候选规划校验。"}
               for name, schema in fields.items()}
    return {"type": "object", "additionalProperties": False,
        "required": ["search_space", "max_trials", "timeout_seconds", "seed"],
        "description_zh": "有限串行搜索，Windows受控节点进程/CPU/ONNX，须五数组合同与显式幂等键；失败重试须隔离数值预检并计入根时间预算。仅停止凭据不允许续训；不支持incremental或任意组合。",
        "properties": {
            "max_trials": {"type": "integer", "minimum": 1, "maximum": 16,
                           "description_zh": "执行候选数，不超过组合数；候选数乘固定epochs不超过256。"},
            "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 3600,
                                "description_zh": "搜索、预检恢复和交付的累计时间预算（秒）。"},
            "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1,
                     "description_zh": "候选顺序种子，不覆盖模型训练seed。"},
            "search_space": {"type": "object", "minProperties": 1, "additionalProperties": False,
                "properties": choices,
                "description_zh": "预置结构搜索lr/batch_size及结构字段；自定义结构只搜索lr/batch_size/完整component_definition，组合乘积≤256。"}}}


def require_public_search_ready(graph, *, new_training=False):
    """Permit new searches here; retries must use dedicated paid admission.

    Internal authority reconstruction must not call this public-route gate.
    Validate configuration first so invalid candidates retain useful errors.
    """
    from dsnnml.domain.execution import ProductionReadinessError
    for node in graph.nodes:
        if node.component == "TransformerAnomalyDetector" and "hpo" in node.parameters:
            try:
                plan_anomaly_parameters(node.parameters)
            except (ValueError, TypeError) as exc:
                raise ProductionReadinessError(str(exc)) from exc
            if new_training and len(graph.nodes) == 1 and graph.training_mode.value == "staged":
                return
            raise ProductionReadinessError(
                "Transformer有限搜索须走独立搜索受理；恢复必须使用专用预算和证据校验，不支持组合搜索。")


def anomaly_parameter_count(parameters):
    """Exact tensor count for an already validated candidate, no model allocation."""
    architecture = parameters.get("component_definition", {}).get("architecture", parameters)
    width, hidden = architecture["d_model"], architecture["ffn_dim"]
    length = architecture.get("max_len", parameters["seq_len"])
    sensors = len(parameters["sensor_variables"])
    return (2 * sensors * width + width + sensors + length * width
            + architecture["n_layers"] * (4 * width * width + 2 * width * hidden + 9 * width + hidden))


def _bounded_candidate(raw):
    parameters = resolve_anomaly_parameters(raw)
    if (parameters["batch_size"] > 1024 or parameters["lr"] > 1 or parameters["seed"] >= 2 ** 32
            or len(parameters["sensor_variables"]) > 4096 or parameters["dropout"] > .8):
        raise ValueError("Transformer search candidate exceeds bounded training configuration")
    length = (parameters["component_definition"]["architecture"]["max_len"]
              if "component_definition" in parameters else parameters["seq_len"])
    for name, (low, high) in LIMITS.items():
        value = length if name == "max_len" else parameters[name]
        if not low <= value <= high:
            raise ValueError("Transformer search architecture exceeds " + name + " limit")
    count = anomaly_parameter_count(parameters)
    scores = parameters["n_heads"] * parameters["seq_len"] ** 2
    if count > MAX_PARAMETERS or scores > 16_777_216:
        raise ValueError("Transformer search parameter or attention budget exceeded")
    # The execution resolver expands custom fields internally. Recipes must
    # retain only the immutable definition, never duplicate structural fields.
    if "component_definition" in parameters:
        for name in STRUCTURAL_FIELDS:
            parameters.pop(name, None)
    return parameters


def plan_anomaly_parameters(raw):
    if "incremental" in raw:
        raise ValueError("Transformer search and parent-weight updates require separate orders")
    spec = raw.get("hpo")
    if not isinstance(spec, dict) or set(spec) != {"search_space", "max_trials", "timeout_seconds", "seed"}:
        raise ValueError("Transformer hpo requires exact search_space/max_trials/timeout_seconds/seed fields")
    count, seconds, seed = spec["max_trials"], spec["timeout_seconds"], spec["seed"]
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError("Transformer max_trials must be an integer in [1,16]")
    if type(seconds) not in (int, float) or not 1 <= seconds <= 3600 or not math.isfinite(seconds):
        raise ValueError("Transformer timeout_seconds must be in [1,3600]")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("Transformer search seed must be uint32")
    base = copy.deepcopy({key: value for key, value in raw.items() if key != "hpo"})
    epochs = base.get("epochs", 20)
    if type(epochs) is not int or epochs < 1 or epochs * count > 256:
        raise ValueError("Transformer total search epoch reservation exceeds 256")
    base = _bounded_candidate(base)
    custom = "component_definition" in base
    allowed = {"lr", "batch_size", "component_definition"} if custom else {
        "lr", "batch_size", "d_model", "n_heads", "n_layers", "ffn_dim", "dropout"}
    space = spec["search_space"]
    if not isinstance(space, dict) or not space or set(space) - allowed:
        raise ValueError("Transformer search supports only " + ", ".join(sorted(allowed)))
    owned = copy.deepcopy(space)
    product = 1
    for name, values in owned.items():
        if not isinstance(values, list) or not 1 <= len(values) <= 16:
            raise ValueError("Transformer choices must contain 1..16 values")
        try:
            encoded = [json.dumps(float(v) if name in {"lr", "dropout"} and type(v) in (int, float) else v,
                                  sort_keys=True, allow_nan=False) for v in values]
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("invalid Transformer candidate value") from error
        if len(set(encoded)) != len(encoded):
            raise ValueError("duplicate Transformer search choices")
        product *= len(values)
    if product > 256 or count > product:
        raise ValueError("Transformer candidate product must be <=256 and cover max_trials")
    identities = {}
    if custom:
        definition = base["component_definition"]
        identities[(definition["component_id"], definition["component_version"])] = definition["definition_sha256"]
    names = sorted(owned)
    candidates = []
    # Check ALL choices, not just sampled ones: random ordering must not hide
    # incompatible attention widths, oversized models or identity conflicts.
    for combination in itertools.product(*(owned[name] for name in names)):
        candidate = _bounded_candidate({**base, **dict(zip(names, combination))})
        if custom:
            definition = candidate["component_definition"]
            key = (definition["component_id"], definition["component_version"])
            digest = definition["definition_sha256"]
            if key in identities and identities[key] != digest:
                raise ValueError("Transformer component identity/version has conflicting definitions")
            identities[key] = digest
        candidates.append(copy.deepcopy(candidate))
    random.Random(seed).shuffle(candidates)
    return candidates[:count]
