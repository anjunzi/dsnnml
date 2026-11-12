"""Pure SAC design contract and size planning; no model construction or Torch."""

import copy
import hashlib
import json
import re

MAX_PARAMETERS = 1_000_000
CONTRACT = "sac-mlp-v1"


def _field(description, **schema):
    return dict(schema, description=description, description_zh=description)


def sac_definition_schema():
    width = _field("隐藏层宽度，整数1至256。", type="integer", minimum=1, maximum=256)
    architecture = {
        "contract": _field("高斯Actor、双Critic与双目标网络的受控MLP结构。", type="string", const=CONTRACT),
        "actor_hidden_dims": _field("Actor隐藏层宽度列表；1至4层；推荐[32,32]。", type="array", minItems=1,
                                   maxItems=4, items=copy.deepcopy(width), default=[32, 32]),
        "critic_hidden_dims": _field("两个独立Critic及各自目标网络使用相同层宽；1至4层，推荐[32,32]。",
                                    type="array", minItems=1, maxItems=4, items=width, default=[32, 32]),
        "activation": _field("每个隐藏Linear后固定ReLU；输出头不使用ReLU。", type="string", const="relu"),
    }
    properties = {
        "schema_version": _field("定义版本。", type="string", const="1.0"),
        "component_id": _field("外部组件库分配的新组件身份。", type="string", pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
        "component_version": _field("外部管理的不可变版本。", type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "display_name": _field("非空白中文或其它显示名称。", type="string", minLength=1, maxLength=128, pattern=r"\S"),
        "base_component": _field("基础执行器类型；设计有效尚不代表可以训练。", type="string", const="SACAgent"),
        "architecture": _field("仅内部网络设计，不含环境、训练超参、父权重或组合连线。", type="object",
                               additionalProperties=False, required=list(architecture), properties=architecture),
        "definition_sha256": _field("规范化完整定义的SHA256，非签名或生产资格。", type="string", pattern="^[0-9a-f]{64}$"),
    }
    return dict(type="object", additionalProperties=False, required=list(properties), properties=properties)


def validate_sac_definition(raw, *, require_digest=True):
    keys = set(sac_definition_schema()["required"]) - {"definition_sha256"}
    if (not isinstance(raw, dict) or not keys <= set(raw) or set(raw) - keys - {"definition_sha256"}
            or require_digest and "definition_sha256" not in raw):
        raise ValueError("SAC definition requires exact supported fields")
    if raw["schema_version"] != "1.0" or raw["base_component"] != "SACAgent":
        raise ValueError("unsupported SAC definition type/version")
    for key, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                         ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[key], str) or not re.fullmatch(pattern, raw[key]):
            raise ValueError("invalid " + key)
    if not isinstance(raw["display_name"], str) or not raw["display_name"].strip() or len(raw["display_name"]) > 128:
        raise ValueError("invalid display_name")
    validate_sac_architecture(raw["architecture"])
    definition = copy.deepcopy({k: v for k, v in raw.items() if k != "definition_sha256"})
    try:
        encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("definition requires valid UTF-8") from exc
    digest = hashlib.sha256(encoded).hexdigest()
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("definition_sha256 mismatch")
    definition["definition_sha256"] = digest
    return definition


def validate_sac_architecture(arch):
    """Validate shared structure without inventing a saved component identity."""
    if not isinstance(arch, dict) or set(arch) != {"contract", "actor_hidden_dims", "critic_hidden_dims", "activation"}:
        raise ValueError("invalid SAC architecture fields")
    if arch["contract"] != CONTRACT or arch["activation"] != "relu":
        raise ValueError("unsupported SAC contract/activation")
    for key in ("actor_hidden_dims", "critic_hidden_dims"):
        values = arch[key]
        if (not isinstance(values, list) or not 1 <= len(values) <= 4
                or any(type(v) is not int or not 1 <= v <= 256 for v in values)):
            raise ValueError("invalid architecture." + key)


def _layers(prefix, in_dim, widths):
    layers = []
    for index, out_dim in enumerate(widths):
        layers.append(dict(module=prefix + "." + str(index * 2), operation="Linear+ReLU",
                           input_dim=in_dim, output_dim=out_dim, parameter_count=(in_dim + 1) * out_dim))
        in_dim = out_dim
    return layers


def sac_architecture_plan(definition, *, state_dim, action_dim):
    pinned = validate_sac_definition(definition)
    return dict(sac_parameter_plan(pinned["architecture"], state_dim=state_dim, action_dim=action_dim),
                definition=pinned, production_training_supported=True)


def sac_parameter_plan(arch, *, state_dim, action_dim):
    """Shared structure/count rules for saved designs and preset explanations."""
    validate_sac_architecture(arch)
    for key, value in (("state_dim", state_dim), ("action_dim", action_dim)):
        if type(value) is not int or not 1 <= value <= 16:
            raise ValueError(key + " must be an integer in 1..16")
    actor = _layers("actor.body", state_dim, arch["actor_hidden_dims"])
    head = (arch["actor_hidden_dims"][-1] + 1) * action_dim
    for name in ("mean", "log_std"):
        actor.append(dict(module="actor." + name, operation="Linear", input_dim=arch["actor_hidden_dims"][-1],
                          output_dim=action_dim, parameter_count=head))
    critics = []
    for name in ("q1", "q2", "q1_t", "q2_t"):
        layers = _layers(name + ".net", state_dim + action_dim, arch["critic_hidden_dims"])
        layers.append(dict(module=name + ".net." + str(2 * len(arch["critic_hidden_dims"])), operation="Linear",
                           input_dim=arch["critic_hidden_dims"][-1], output_dim=1,
                           parameter_count=arch["critic_hidden_dims"][-1] + 1))
        critics.append(dict(module=name, update="soft_update" if name.endswith("_t") else "optimizer",
                            layers=layers, parameter_count=sum(v["parameter_count"] for v in layers)))
    actor_count = sum(v["parameter_count"] for v in actor)
    critic_count = critics[0]["parameter_count"]
    optimizer_count = actor_count + 2 * critic_count + 1  # automatic log_alpha
    if optimizer_count > MAX_PARAMETERS:
        raise ValueError("SAC optimizer parameter budget exceeded")
    return dict(state_dim=state_dim, action_dim=action_dim,
                actor_layers=actor, critics=critics, actor_parameter_count=actor_count,
                critic_parameter_count=critic_count, temperature_parameter_count=1,
                optimizer_parameter_count=optimizer_count, target_parameter_count=2 * critic_count,
                total_network_parameter_count=optimizer_count + 2 * critic_count,
                policy_module_parameter_count=actor_count, deterministic_path_parameter_count=actor_count - head,
                fixed_semantics=dict(log_std_bounds=[-20.0, 2.0], action_bounds=[-1.0, 1.0],
                                     critic_input="concat(state, action)", policy_output="tanh(mean)",
                                     environment_contract="offline-control-v1"),
                description_zh="仅结构和参数规模规划；不读环境、不构造网络、不训练。目标网络软更新，不计入优化器参数；策略模块保留双头，确定性输出仅依赖均值头。参数量不是峰值内存、ONNX实测大小或生产资格。")
