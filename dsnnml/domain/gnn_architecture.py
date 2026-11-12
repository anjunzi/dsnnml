"""Pure controlled GNN definitions, resolution and bounded size planning."""

import copy
import hashlib
import json
import math
import re

MAX_PARAMETERS = 5_000_000
STRUCTURAL_FIELDS = ("hidden_dim", "n_layers", "dropout", "aggregator", "n_heads", "attn_leaky_slope")


def gnn_defaults():
    """Owned defaults shared with the graph-native production snapshot builder."""
    return dict(n_rings=8, n_sectors=24, hidden_dim=64, n_layers=3, dropout=.1,
                aggregator="sage", n_heads=8, attn_leaky_slope=.2)


def _field(description, **schema):
    return dict(schema, description=description, description_zh=description)


def gnn_definition_schema():
    architecture = {
        "contract": _field("固定环面图、ReLU、均值图读出及POD系数输出。", type="string", const="gnn-annulus-v1"),
        "hidden_dim": _field("节点隐藏宽度；GAT须能被头数整除。", type="integer", minimum=1, maximum=512),
        "n_layers": _field("消息传递层数量。", type="integer", minimum=1, maximum=8),
        "dropout": _field("消息传递ReLU后的丢弃概率。", type="number", minimum=0, maximum=.8),
        "aggregator": _field("邻域均值或稀疏邻域多头注意力。", type="string", enum=["sage", "gat"]),
        "n_heads": _field("GAT头数；SAGE固定为1且不参与运算。", type="integer", minimum=1, maximum=16),
        "attn_leaky_slope": _field("GAT注意力负斜率；SAGE固定0.2且不参与运算。", type="number", exclusiveMinimum=0, maximum=1),
    }
    properties = {
        "schema_version": _field("定义版本。", type="string", const="1.0"),
        "component_id": _field("外部组件库身份。", type="string", pattern=r"^custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"),
        "component_version": _field("不可变组件版本。", type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"),
        "display_name": _field("非空白显示名称。", type="string", minLength=1, maxLength=128, pattern=r"\S"),
        "base_component": _field("实际执行器名称。", type="string", const="GNNTopologyModel"),
        "architecture": _field("GNN内部结构，不包含POD拟合或组合配方。", type="object", additionalProperties=False,
                               required=list(architecture), properties=architecture),
        "definition_sha256": _field("规范化内容摘要，非签名。", type="string", pattern="^[0-9a-f]{64}$"),
    }
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def validate_gnn_definition(raw, *, require_digest=True):
    keys = set(gnn_definition_schema()["required"]) - {"definition_sha256"}
    if (not isinstance(raw, dict) or not keys <= set(raw) or set(raw) - keys - {"definition_sha256"}
            or (require_digest and "definition_sha256" not in raw)):
        raise ValueError("GNN definition requires exact supported fields")
    if raw["schema_version"] != "1.0" or raw["base_component"] != "GNNTopologyModel":
        raise ValueError("unsupported GNN definition type/version")
    for name, pattern in (("component_id", r"custom:[A-Za-z0-9][A-Za-z0-9._-]{0,95}"),
                          ("component_version", r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")):
        if not isinstance(raw[name], str) or not re.fullmatch(pattern, raw[name]):
            raise ValueError("invalid " + name)
    if not isinstance(raw["display_name"], str) or not raw["display_name"].strip() or len(raw["display_name"]) > 128:
        raise ValueError("invalid display_name")
    validate_gnn_architecture(raw["architecture"])
    definition = copy.deepcopy({k: v for k, v in raw.items() if k != "definition_sha256"})
    for name in ("dropout", "attn_leaky_slope"):
        definition["architecture"][name] = float(definition["architecture"][name])
    try:
        encoded = json.dumps(definition, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("definition requires valid UTF-8") from exc
    digest = hashlib.sha256(encoded).hexdigest()
    if "definition_sha256" in raw and raw["definition_sha256"] != digest:
        raise ValueError("definition_sha256 mismatch")
    definition["definition_sha256"] = digest
    return definition


def validate_gnn_architecture(arch, *, canonical_inactive=True):
    """Pinned SAGE canonicalizes inactive settings; presets keep their identity."""
    if not isinstance(arch, dict) or set(arch) != set(STRUCTURAL_FIELDS) | {"contract"}:
        raise ValueError("invalid GNN architecture fields")
    if arch["contract"] != "gnn-annulus-v1" or arch["aggregator"] not in ("sage", "gat"):
        raise ValueError("unsupported GNN contract/aggregator")
    for name, maximum in (("hidden_dim", 512), ("n_layers", 8), ("n_heads", 16)):
        if type(arch[name]) is not int or not 1 <= arch[name] <= maximum:
            raise ValueError("invalid architecture." + name)
    for name, low, high in (("dropout", 0, .8), ("attn_leaky_slope", 0, 1)):
        value = arch[name]
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            raise ValueError("invalid architecture." + name)
    if arch["attn_leaky_slope"] <= 0:
        raise ValueError("attention slope must be positive")
    if arch["aggregator"] == "gat" and arch["hidden_dim"] % arch["n_heads"]:
        raise ValueError("hidden_dim must be divisible by n_heads")
    if canonical_inactive and arch["aggregator"] == "sage" and (arch["n_heads"] != 1 or arch["attn_leaky_slope"] != .2):
        raise ValueError("SAGE uses canonical inactive heads=1 and slope=0.2")


def gnn_architecture_plan(definition, *, cond_dim, n_rings, n_sectors, n_vars, pod_modes):
    pinned = validate_gnn_definition(definition)
    if pod_modes is None:
        raise ValueError("invalid pod_modes")
    return dict(gnn_parameter_plan(pinned["architecture"], cond_dim=cond_dim, n_rings=n_rings,
        n_sectors=n_sectors, n_vars=n_vars, pod_modes=pod_modes), definition=pinned, production_training_supported=True)


def gnn_parameter_plan(arch, *, cond_dim, n_rings, n_sectors, n_vars, pod_modes, canonical_inactive=True):
    """Pure bounded arithmetic; unbound POD rank has no exact total count."""
    validate_gnn_architecture(arch, canonical_inactive=canonical_inactive)
    for name, value, maximum in (("cond_dim", cond_dim, 256), ("n_rings", n_rings, 1024),
                                ("n_sectors", n_sectors, 1024), ("n_vars", n_vars, 32), ("pod_modes", pod_modes, 512)):
        if name == "pod_modes" and value is None:
            continue
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError("invalid " + name)
    nodes = n_rings * n_sectors
    if nodes > 1024:
        raise ValueError("GNN topology dimensions exceed contract")
    if pod_modes is not None and pod_modes > nodes * n_vars:
        raise ValueError("GNN POD dimensions exceed contract")
    h = arch["hidden_dim"]
    layer = 2 * h * h + h if arch["aggregator"] == "sage" else h * h + 3 * h
    base = (cond_dim + 4) * h + arch["n_layers"] * layer + h * h + h
    count = None if pod_modes is None else base + (h + 1) * pod_modes
    if base + h + 1 > MAX_PARAMETERS or (count is not None and count > MAX_PARAMETERS):
        raise ValueError("GNN parameter budget exceeded")
    return {"parameter_count": count, "graph_nodes": nodes,
            "adjacency_elements": nodes * nodes,
            "pod_basis_elements": None if pod_modes is None else nodes * n_vars * pod_modes}


def resolve_gnn_parameters(parameters):
    """Resolve only a raw node definition, never mutate the saved recipe."""
    result = copy.deepcopy(parameters)
    if "component_definition" not in result:
        return result
    if any(key in result for key in (*STRUCTURAL_FIELDS, "hpo")):
        raise ValueError("custom GNN cannot combine definition with structural fields/hpo")
    definition = validate_gnn_definition(result["component_definition"])
    result["component_definition"] = definition
    result.update({key: definition["architecture"][key] for key in STRUCTURAL_FIELDS})
    return result
