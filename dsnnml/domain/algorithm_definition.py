"""Read-only derived algorithm configurations; never fit or grant execution."""

import copy
import hashlib
import json
import math
import re

CONTRACTS = {
    "PODReducer": "pod-configuration-v1",
    "DMDReducer": "dmd-configuration-v1",
    "KrylovReducer": "krylov-configuration-v1",
    "BalancedTruncationReducer": "balanced-truncation-configuration-v1",
    "RBFLifter": "rbf-configuration-v1",
}
MAX_PLANNED_ELEMENTS = 16_777_216


def _field(text, **schema):
    return dict(schema, description=text, description_zh=text)


def _configuration_schema(component):
    if component not in CONTRACTS:
        raise ValueError("unsupported derived algorithm")
    fields = {"contract": _field("受控算法配置合同，不是拟合制品。", type="string", const=CONTRACTS[component])}
    if component in ("PODReducer", "DMDReducer"):
        fields.update(
            n_modes=_field("固定模态数；null表示按能量选择，实际阶数须拟合确认。", type=["integer", "null"], minimum=1, maximum=4096),
            energy_threshold=_field("模态能量阈值；显式n_modes时仍记录但不决定阶数。", type="number", exclusiveMinimum=0, maximum=1),
        )
        if component == "DMDReducer":
            fields["dt"] = _field("采样时间间隔；必须与实际时序一致，单位由数据合同说明。", type="number", exclusiveMinimum=0, maximum=1e12)
    elif component in ("KrylovReducer", "BalancedTruncationReducer"):
        fields["order"] = _field("目标阶数；须小于实际状态维度，数值可降阶性另验。", type="integer", minimum=1, maximum=4096)
        if component == "KrylovReducer":
            fields["expansion_point"] = _field("实数展开点；矩阵可逆性须依据实际系统检查。", type="number", minimum=-1e12, maximum=1e12)
    else:
        fields["c"] = _field("RBF形状参数；null表示用拟合样本自动选择。", type=["number", "null"], exclusiveMinimum=0, maximum=1e12)
        fields["ridge"] = _field("相对岭正则系数；有限正数，本配置首版不超过1。", type="number", exclusiveMinimum=0, maximum=1)
    return fields


def algorithm_definition_schema(component):
    config = _configuration_schema(component)
    properties = {
        "schema_version": _field("定义版本。", type="string", const="1.0"),
        "component_id": _field("外部派生组件身份。", type="string", pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
        "component_version": _field("固定不可变版本。", type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "display_name": _field("非空白名称。", type="string", minLength=1, maxLength=128, pattern=r"\S"),
        "base_component": _field("算法类型，不是业务组件身份。", type="string", const=component),
        "configuration": _field("算法配置，不含数据、坐标、权重或已拟合算子。", type="object",
                                additionalProperties=False, required=list(config), properties=config),
        "definition_sha256": _field("规范化配置摘要，非拟合结果摘要或签名。", type="string", pattern="^[0-9a-f]{64}$"),
    }
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def validate_algorithm_definition(raw, *, require_digest=True):
    if not isinstance(raw, dict) or not isinstance(raw.get("base_component"), str):
        raise ValueError("derived definition requires a supported base_component")
    component = raw["base_component"]
    schema = algorithm_definition_schema(component)
    keys = set(schema["required"]) - {"definition_sha256"}
    if (not keys <= set(raw) or set(raw) - keys - {"definition_sha256"}
            or (require_digest and "definition_sha256" not in raw) or raw["schema_version"] != "1.0"):
        raise ValueError("derived definition requires exact supported fields/version")
    for key, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                         ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[key], str) or not re.fullmatch(pattern, raw[key]):
            raise ValueError("invalid " + key)
    if not isinstance(raw["display_name"], str) or not raw["display_name"].strip() or len(raw["display_name"]) > 128:
        raise ValueError("invalid display_name")
    normalized = copy.deepcopy({key: value for key, value in raw.items() if key != "definition_sha256"})
    normalized["configuration"] = validate_algorithm_configuration(component, raw["configuration"])
    try:
        digest = hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    except UnicodeError as exc:
        raise ValueError("definition requires valid UTF-8") from exc
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("definition_sha256 mismatch")
    normalized["definition_sha256"] = digest
    return normalized


def validate_algorithm_configuration(component, config):
    """Shared bounded configuration without fabricating a saved identity."""
    fields = _configuration_schema(component)
    if not isinstance(config, dict) or set(config) != set(fields) or config["contract"] != CONTRACTS[component]:
        raise ValueError("configuration requires exact algorithm fields/contract")
    normalized = copy.deepcopy(config)
    for key, rule in fields.items():
        if key == "contract":
            continue
        value = config[key]
        kinds = rule["type"] if isinstance(rule["type"], list) else [rule["type"]]
        if value is None and "null" in kinds:
            continue
        if "integer" in kinds:
            valid = type(value) is int
        else:
            valid = type(value) in (float, int)
        if not valid:
            raise ValueError("invalid configuration." + key)
        if (("minimum" in rule and value < rule["minimum"])
                or ("exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"])
                or value > rule["maximum"]):
            raise ValueError("out of range configuration." + key)
        if not math.isfinite(value):
            raise ValueError("nonfinite configuration." + key)
        if "number" in kinds:
            normalized[key] = float(value)
    return normalized


def snapshot_dimension_plan(component, n_modes, *, samples, features):
    """Snapshot/basis bounds shared by existing planning and static explanations.

    samples=None describes an already-fitted call whose fit size is undeclared;
    it does not invent a fit sample count or prove numerical rank.
    """
    if component not in ("PODReducer", "DMDReducer"):
        raise ValueError("unsupported snapshot component")
    if type(features) is not int or not 1 <= features <= 1_000_000:
        raise ValueError("features must be a strict positive integer <= 1000000")
    minimum = 2 if component == "PODReducer" else 3
    if samples is not None and (type(samples) is not int or not minimum <= samples <= 1_000_000):
        raise ValueError("insufficient or invalid snapshot count")
    available = features if samples is None else min(features, samples - (component == "DMDReducer"))
    if n_modes is not None and (type(n_modes) is not int or not 1 <= n_modes <= available):
        raise ValueError("requested modes exceed matrix dimension")
    elements = {"snapshot_elements": None if samples is None else samples * features,
                "basis_or_modes_elements_upper_bound": features * (available if n_modes is None else n_modes)}
    if sum(value for value in elements.values() if value is not None) > MAX_PLANNED_ELEMENTS:
        raise ValueError("read-only planning element budget exceeded")
    return {"available_modes": available, "array_elements": elements}


def rbf_dimension_plan(*, source_points, target_points, coordinate_dim, fit_samples):
    """Shared RBF planning bounds; None never invents unavailable fit rows."""
    for name, value in (("source_points", source_points), ("target_points", target_points),
                        ("coordinate_dim", coordinate_dim), ("fit_samples", fit_samples)):
        if name == "fit_samples" and value is None:
            continue
        if type(value) is not int or not 1 <= value <= 1_000_000:
            raise ValueError("invalid " + name)
    elements = {"source_kernel_elements": source_points ** 2,
                "lift_operator_elements": source_points * target_points,
                "fit_sample_elements": None if fit_samples is None else fit_samples * source_points,
                "coordinate_elements": (source_points + target_points) * coordinate_dim}
    if sum(value for value in elements.values() if value is not None) > MAX_PLANNED_ELEMENTS:
        raise ValueError("read-only planning element budget exceeded")
    return elements


def rom_dimension_plan(component, order, *, states, inputs, outputs):
    """Shared full-system sizes and existing ROM production planning limits."""
    if component not in ("KrylovReducer", "BalancedTruncationReducer"):
        raise ValueError("unsupported ROM component")
    if any(type(x) is not int or not 1 <= x <= 1_000_000 for x in (states, inputs, outputs)):
        raise ValueError("dimensions must be strict positive integers <= 1000000")
    if type(order) is not int or not 1 <= order < states:
        raise ValueError("order must be smaller than states")
    if component == "KrylovReducer" and (inputs != 1 or outputs != 1):
        raise ValueError("current Krylov production contract is SISO")
    elements = {"A_elements": states ** 2, "B_elements": states * inputs,
                "C_elements": outputs * states, "D_elements": outputs * inputs}
    if sum(elements.values()) > MAX_PLANNED_ELEMENTS:
        raise ValueError("read-only planning element budget exceeded")
    return elements


def algorithm_definition_plan(definition, dimensions):
    pinned = validate_algorithm_definition(definition)
    component, config = pinned["base_component"], pinned["configuration"]
    if component in ("PODReducer", "DMDReducer"):
        names = {"samples", "features"}
    elif component in ("KrylovReducer", "BalancedTruncationReducer"):
        names = {"states", "inputs", "outputs"}
    else:
        names = {"source_points", "target_points", "coordinate_dim", "fit_samples"}
    if not isinstance(dimensions, dict) or set(dimensions) != names:
        raise ValueError("dimensions require exactly " + ",".join(sorted(names)))
    if any(type(x) is not int or not 1 <= x <= 1_000_000 for x in dimensions.values()):
        raise ValueError("dimensions must be strict positive integers <= 1000000")
    d = dimensions
    if component in ("PODReducer", "DMDReducer"):
        elements = snapshot_dimension_plan(component, config["n_modes"], samples=d["samples"],
                                           features=d["features"])["array_elements"]
        notes = ["实际数值秩、能量达标与退化奇异值必须拟合验证；自动阶数仅返回尺寸上界。"]
    elif component in ("KrylovReducer", "BalancedTruncationReducer"):
        elements = rom_dimension_plan(component, config["order"], **d)
        notes = ["仅规划连续时间系统尺寸；稳定性、可控/可观性、展开点可逆性需实际矩阵验证。"]
    else:
        elements = rbf_dimension_plan(**d)
        notes = ["坐标重复、病态矩阵、自动形状参数选择与独立验证误差必须拟合检查。"]
    if sum(elements.values()) > MAX_PLANNED_ELEMENTS:
        raise ValueError("read-only planning element budget exceeded")
    return {"definition": pinned, "dimensions": dict(d), "array_elements": elements,
            "data_checks_required_zh": notes,
            "production_training_supported": True,
            "description_zh": "仅尺寸与配置规划；元素数不是内存峰值/耗时保证，未读取数据或拟合。"}


def algorithm_design_capabilities():
    return [{"base_component": name, "contract": contract, "definition_schema": algorithm_definition_schema(name),
             "max_trainable_parameters": 0, "validation_endpoint": "POST /component-definitions/validate",
             "planning_endpoint": "POST /component-definitions/algorithm/plan",
             "execution_parameter": "recipe_snapshot.nodes[].parameters.component_definition",
             "execution_shapes": (["reduction", "field_surrogate", "same_grid_temporal_v1"] if name == "PODReducer" else
                                  ["reconstruction" if name == "RBFLifter" else "reduction"]),
             "production_training_supported": True, "hpo_supported": False,
             "description_zh": ("派生POD支持独立CPU及POD→自定义GNN或同网格LSTM→Decoder固定CPU组合；GNN组合可附单固定单变量场PINNConstraint，同网格LSTM组合仍无PINN；不支持任意PDE/动态权重/HPO/GPU。候选冻结父基底及相应预处理/物理规则，定义不是已拟合基底，配置字段不得重复提交；目录说明不是订单或父模型准入许可。"
                                if name == "PODReducer" else
                                "派生算法配置接通独立CPU拟合与交付；仅staged单节点，不是已拟合基底或父权重。结构配置不得重复提交；外部保存版本，预置算法原路径不变。")}
            for name, contract in CONTRACTS.items()]


def resolve_algorithm_parameters(component, parameters):
    """Bind a saved definition without mutating graph or preset parameters."""
    result = copy.deepcopy(parameters)
    if "component_definition" not in result:
        return result
    pinned = validate_algorithm_definition(result["component_definition"])
    if pinned["base_component"] != component:
        raise ValueError("definition base_component differs from execution component")
    fields = set(pinned["configuration"]) - {"contract"}
    if fields & set(result):
        raise ValueError("definition configuration cannot be repeated in node parameters")
    extra = {"columns", "time_column"} if component in ("PODReducer", "DMDReducer") else (
        {"field_variables"} if component == "RBFLifter" else {"frequency_min", "frequency_max", "frequency_points"})
    if set(result) - extra - {"component_definition"}:
        raise ValueError("unsupported custom algorithm node parameters")
    result["component_definition"] = pinned
    result.update({key: pinned["configuration"][key] for key in fields})
    return result
