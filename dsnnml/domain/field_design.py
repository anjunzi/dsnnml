"""Pure joint planning for derived POD/GNN; never grants production admission."""

from dsnnml.domain.algorithm_definition import (
    algorithm_definition_plan,
    resolve_algorithm_parameters,
)
from dsnnml.domain.gnn_architecture import gnn_architecture_plan, resolve_gnn_parameters
from dsnnml.domain.gnn_incremental import field_candidate_nodes, field_candidate_physics
from dsnnml.domain.model_graph import ModelGraph


def plan_field_design(recipe_snapshot, train_samples):
    """Plan dimensions using training rows only, without fitting a basis."""
    if type(train_samples) is not int or not 2 <= train_samples <= 1_000_000:
        raise ValueError("train_samples must be an integer in [2, 1000000]")
    if not isinstance(recipe_snapshot, dict):
        raise ValueError("recipe_snapshot must be an object")
    for key, counts in (("nodes", (3, 4)), ("edges", (2,))):
        values = recipe_snapshot.get(key)
        if not isinstance(values, list) or len(values) not in counts or any(not isinstance(v, dict) for v in values):
            raise ValueError(key + " must contain " + str(counts) + " objects")
    for node in recipe_snapshot["nodes"]:
        if type(node.get("trainable", False)) is not bool or not isinstance(node.get("parameters", {}), dict):
            raise ValueError("node trainable/parameters have invalid types")
    graph = ModelGraph.from_dict(recipe_snapshot)
    pod, network, decoder = field_candidate_nodes(graph)
    physics = field_candidate_physics(graph)
    if set(pod.parameters) != {"component_definition"} or decoder.parameters:
        raise ValueError("POD requires only component_definition; decoder owns no configuration or basis")
    if "component_definition" not in network.parameters or "incremental" in network.parameters:
        raise ValueError("planning requires a fixed GNN definition, not a candidate parent")
    pod_parameters = resolve_algorithm_parameters("PODReducer", pod.parameters)
    parameters = resolve_gnn_parameters(network.parameters)
    variables = {}
    for key in ("condition_variables", "field_variables"):
        values = parameters.get(key)
        if (not isinstance(values, list) or not values
                or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(key + " requires unique non-empty ordered names")
        variables[key] = values
    n_vars = parameters.get("n_vars", len(variables["field_variables"]))
    if type(n_vars) is not int or n_vars != len(variables["field_variables"]):
        raise ValueError("n_vars differs from field_variables")
    rings, sectors = parameters.get("n_rings", 8), parameters.get("n_sectors", 24)
    # Validate dimensions before multiplying values supplied by callers.
    gnn_architecture_plan(parameters["component_definition"], cond_dim=len(variables["condition_variables"]),
                          n_rings=rings, n_sectors=sectors, n_vars=n_vars, pod_modes=1)
    features = rings * sectors * n_vars
    pod_plan = algorithm_definition_plan(pod_parameters["component_definition"],
                                         {"samples": train_samples, "features": features})
    modes = pod_parameters["n_modes"] or min(train_samples, features)
    network_plan = gnn_architecture_plan(parameters["component_definition"],
        cond_dim=len(variables["condition_variables"]), n_rings=rings, n_sectors=sectors,
        n_vars=n_vars, pod_modes=modes)
    # These nested planners describe standalone capabilities; do not leak those
    # flags as evidence that this composite can already run.
    pod_plan.pop("production_training_supported")
    network_plan.pop("production_training_supported")
    return {
        "contract": "derived-pod-gnn-design-v1", "graph_id": graph.graph_id,
        "production_training_supported": True,
        "train_samples": train_samples, "field_features": features,
        "pod_modes": modes, "pod_modes_is_upper_bound": pod_parameters["n_modes"] is None,
        "pod": pod_plan, "network": network_plan,
        **({"physics": physics} if physics is not None else {}),
        "ownership": {"basis_fit_node": pod.node_id, "trainable_node": network.node_id,
                      "basis_consumer_node": decoder.node_id, "candidate_basis_policy": "frozen_parent"},
        "required_checks_zh": [
            "train_samples仅为调用方声明的训练切分行数；未读取数据或验证切分。",
            "POD自动阶数仅为尺寸上界；拟合实际阶数后必须重新检查GNN输出维度和预算。",
            "POD与条件输入必须绑定同一不可变数据制品；轴、变量顺序、单位及切分另验。",
            "候选须继承父基底张量而非重新拟合；配置摘要不等于基底制品摘要。",
            "仅固定POD/GNN/Decoder，可附单个固定单变量场物理约束，CPU路径；规划通过不代表当前数据、候选父制品或生产单已获准。",
            "物理规则及权重绑定配方；实际场算子/基底/归一化和父物理证据在数据与执行阶段重验，不支持任意PDE。",
        ],
    }
