"""Pure order control planning, shared by admission and execution.

Does not grant qualification, create Runs, reserve budgets or load policy/data.
Configured public admission must separately verify qualification and runtime.
"""

import hashlib
from dataclasses import dataclass
from types import SimpleNamespace

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import validate_initialization
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.cnn_control_plan import CNNControlPlan, plan_cnn_control
from dsnnml.service.cnn_control_schemas import CNNTrainingControl


@dataclass(frozen=True)
class CNNOrderControlPlan:
    node_id: str
    budget_seconds: int
    plan: CNNControlPlan


def plan_order_control(order, *, device):
    """No control key means ordinary training; null/invalid control never does."""
    if "training_control" not in order:
        return None
    control = CNNTrainingControl.model_validate(order["training_control"])
    order_id = order.get("order_id")
    if type(order_id) is not str or not order_id or order_id != order_id.strip():
        raise ValueError("控制计划必须绑定非空生产单ID")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    policy = validate_initialization(profile, order)
    if (len(graph.nodes) != 1 or graph.nodes[0].component != "CNNFieldEncoder"
            or graph.nodes[0].node_id != control.node_id or policy == "import_onnx"
            or device != "cpu" or order.get("requested_delivery_format") != "onnx"):
        raise ValueError("控制训练仅支持匹配节点的独立CNN、CPU及ONNX交付")
    node = graph.nodes[0]
    context = SimpleNamespace(component=node.component, parameters=node.parameters,
                              runtime=SimpleNamespace(device=device, metadata={}))
    budget_id = "cnn-control-" + hashlib.sha256(order_id.encode("utf-8")).hexdigest()
    plan = plan_cnn_control(context, control.control.model_dump(), control.policy_reference.model_dump(), budget_id=budget_id)
    return CNNOrderControlPlan(node.node_id, control.budget_seconds, plan)
