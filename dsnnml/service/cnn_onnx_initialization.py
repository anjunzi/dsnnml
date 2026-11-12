"""CNN node-worker import initialization, separate from recovery and parents."""

import copy

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.onnx_initialization import (
    FLAT_NORMALIZED_CONTRACT,
    NORMALIZED_CONTRACT,
    plan_import_initialization,
    validate_import_training_data,
)


def initialization_plan(context):
    metadata = context.runtime.metadata if context.runtime is not None else {}
    if "onnx_initialization_order" not in metadata:
        return None
    order = copy.deepcopy(metadata["onnx_initialization_order"])
    if not isinstance(order, dict):
        raise ValueError("CNN导入初始化订单必须为对象。")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    plan = plan_import_initialization(profile, order)
    validate_import_training_data(plan, context.inputs["training_data"].to_dict())
    node = profile.graph.nodes[0]
    if (context.runtime.device != "cpu" or context.node_id != node.node_id
            or context.component != node.component or context.parameters != node.parameters):
        raise ValueError("CNN导入初始化必须匹配冻结订单的完整节点参数、身份及CPU设备。")
    return plan


def initialize_model(context, model):
    """Recheck pinned source in the node worker; do not inherit optimizer/RNG."""
    plan = initialization_plan(context)
    if plan is None:
        return None
    import torch

    from dsnnml.service.onnx_initialization_preview import _read_source
    from dsnnml.training.onnx_initialization import load_initialization

    raw = _read_source(plan["source"]["artifact"])
    flattened = plan["source"]["contract"] == FLAT_NORMALIZED_CONTRACT
    normalized = plan["source"]["contract"] in (NORMALIZED_CONTRACT, FLAT_NORMALIZED_CONTRACT)
    manifest, state = load_initialization(raw, plan["source"]["artifact"]["checksum"][7:], plan["target"],
                                          normalization_wrapper=normalized, flattened_input=flattened)
    model.load_state_dict(state, strict=True)
    c, k = len(plan["target"]["input_variables"]), len(plan["target"]["output_variables"])
    normalization = (torch.zeros(c), torch.ones(c), torch.zeros(k), torch.ones(k))
    if normalized:
        statistics = manifest["normalization_parameters"]
        normalization = tuple(torch.tensor(statistics[key], dtype=torch.float32)
                              for key in ("input_mean", "input_scale", "output_mean", "output_scale"))
    identity = {"policy": "import_onnx", "initialization_sha256": plan["initialization_sha256"],
                "artifact_checksum": plan["source"]["artifact"]["checksum"],
                "initial_state_sha256": manifest["initial_state_sha256"],
                "normalization": manifest["normalization"], "optimizer": "new", "rng": "recipe_seed"}
    if normalized:
        identity.update(normalization_sha256=manifest["normalization_sha256"], loss=manifest["loss"])
    if flattened:
        identity.update(input_layout=copy.deepcopy(manifest["input_layout"]),
                        input_layout_sha256=manifest["input_layout_sha256"])
    return normalization, identity
