"""Fixed temporal definition planning and runtime identity binding."""

import copy

from dsnnml.domain.algorithm_definition import algorithm_definition_plan
from dsnnml.domain.lstm_architecture import lstm_architecture_plan, validate_lstm_definition
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.pod_identity import resolve_field_pod_parameters
from dsnnml.domain.temporal_geometry import (
    temporal_rank_bound,
    temporal_split_ranges,
    temporal_window_count,
)
from dsnnml.domain.temporal_graph import validate_temporal_graph


def resolve_temporal_design(recipe_snapshot):
    """Resolve definitions on a copy, then use the existing temporal contract."""
    if not isinstance(recipe_snapshot, dict):
        raise ValueError("recipe_snapshot must be an object")
    raw = copy.deepcopy(recipe_snapshot)
    nodes = raw.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != 3 or any(not isinstance(n, dict) for n in nodes):
        raise ValueError("temporal design requires exactly three nodes")
    definitions = {}
    for node in nodes:
        if type(node.get("trainable", False)) is not bool:
            raise ValueError("trainable must be boolean")
        params = node.get("parameters", {})
        if not isinstance(params, dict):
            raise ValueError("node parameters must be an object")
        component = node.get("component")
        if component == "PODReducer":
            if "component_definition" not in params:
                raise ValueError("temporal design requires a derived POD definition")
            resolved = resolve_field_pod_parameters(params)
            definitions[component] = resolved.pop("component_definition")
            node["parameters"] = resolved
        elif component == "LSTMBlackbox":
            if "component_definition" not in params or set(params) - {"component_definition", "epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches"}:
                raise ValueError("temporal LSTM requires a definition and training budget only")
            pinned = validate_lstm_definition(params["component_definition"])
            definitions[component] = pinned
            node["parameters"] = {k: v for k, v in params.items() if k != "component_definition"}
            node["parameters"].update(hidden_dims=list(pinned["architecture"]["hidden_dims"]),
                                      dropout=pinned["architecture"]["dropout"])
    graph = ModelGraph.from_dict(raw)
    validate_temporal_graph(graph)
    if set(definitions) != {"PODReducer", "LSTMBlackbox"}:
        raise ValueError("temporal design requires POD and LSTM definitions")
    return graph, definitions


def plan_temporal_design(recipe_snapshot, total_rows):
    """Plan row/window/rank bounds without reading a dataset or fitting."""
    if type(total_rows) is not int or not 3 <= total_rows <= 1_000_000:
        raise ValueError("total_rows requires an integer in [3, 1000000]")
    graph, definitions = resolve_temporal_design(recipe_snapshot)
    data = graph.metadata["temporal_data"]
    splits = {}
    for name, start, stop in temporal_split_ranges(total_rows, data.get("train_fraction", .7), data.get("validation_fraction", .15)):
        count = temporal_window_count(start, stop, data["sequence_length"], data.get("stride", 1))
        splits[name] = {"start": start, "stop": stop, "rows": stop - start, "windows": count}
    train_stop = splits["train"]["stop"]
    features = len(data["point_ids"]) * len(data["field_variables"])
    pod = definitions["PODReducer"]
    requested = pod["configuration"]["n_modes"]
    available = temporal_rank_bound(train_stop, features)
    if requested is not None and requested > available:
        raise ValueError("POD modes exceed centered training-data dimensions")
    modes = requested or available
    pod_plan = algorithm_definition_plan(pod, {"samples": train_stop, "features": features})
    lstm_plan = lstm_architecture_plan(definitions["LSTMBlackbox"], modes, modes)
    pod_plan.pop("production_training_supported")
    lstm_plan.pop("production_training_supported")
    return {"contract": "derived-pod-lstm-design-v1", "production_training_supported": True,
            "total_rows": total_rows, "splits": splits, "field_features": features,
            "pod_modes": modes, "pod_modes_is_upper_bound": requested is None,
            "pod": pod_plan, "network": lstm_plan,
            "ownership": {"pod_fit": "train_rows_only", "normalization_fit": "train_coefficients_only",
                          "candidate_policy": "frozen_parent_basis_and_normalization"},
            "required_checks_zh": ["只按声明行数规划；真实时间必须严格递增且等间隔，数据/轴/单位另验。",
                "各时间段独立构窗，历史和下一步目标不得跨段；不是递归多步预测验收。",
                "自动阶数是中心化训练矩阵尺寸上界，实际拟合后重验LSTM输入输出和参数预算。",
                "仅固定三节点CPU路径；预检不验证当前数据、父制品或生产单资格。"]}


def temporal_graph_definitions(graph):
    if not any("component_definition" in node.parameters for node in graph.nodes):
        return {}
    raw = graph.to_dict()
    for node in raw["nodes"]:
        if node["component"] == "LSTMBlackbox":
            node["parameters"].pop("incremental", None)
    return resolve_temporal_design(raw)[1]


def bind_temporal_definitions(model, definitions):
    """Validate actual fitted dimensions/architecture before attaching identity."""
    from dsnnml.domain.pod_identity import validate_pod_identity

    if not isinstance(definitions, dict) or set(definitions) != {"PODReducer", "LSTMBlackbox"}:
        raise ValueError("temporal definitions require exactly POD and LSTM")
    pod = validate_pod_identity({"config": vars(model.pod.config),
                                "component_definition": definitions["PODReducer"]})
    network = lstm_architecture_plan(definitions["LSTMBlackbox"], model.pod.config.n_modes,
                                     model.pod.config.n_modes)["definition"]
    if (list(model.network.config.hidden_dims) != network["architecture"]["hidden_dims"]
            or model.network.config.dropout != network["architecture"]["dropout"]):
        raise ValueError("temporal LSTM definition differs from actual architecture")
    model.pod.component_definition = copy.deepcopy(pod)
    model.network.component_definition = copy.deepcopy(network)


def model_temporal_definitions(model):
    values = {"PODReducer": getattr(model.pod, "component_definition", None),
              "LSTMBlackbox": getattr(model.network, "component_definition", None)}
    if all(value is None for value in values.values()):
        return {}
    bind_temporal_definitions(model, values)
    return copy.deepcopy(values)
