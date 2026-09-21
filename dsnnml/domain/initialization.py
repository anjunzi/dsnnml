"""Order-scoped fresh initialization shared by admission and execution identity."""

from __future__ import annotations

import hashlib
import json

from dsnnml.domain.execution import ExecutionShape


def retraining_supported(profile=None):
    return profile is None or profile.shape not in {
        ExecutionShape.TEMPORAL_FIELD, ExecutionShape.JOINT_TEMPORAL, ExecutionShape.SAC_SIMULATION,
    }


def initialization_policies(profile=None):
    policies = ["runtime_policy"]
    if retraining_supported(profile) and (profile is None or not any(
        "incremental" in node.parameters for node in profile.graph.nodes
    )):
        policies.append("fresh")
    return policies


def validate_initialization(profile, order):
    policy = order.get("initialization_policy", "runtime_policy")
    if policy not in initialization_policies(profile):
        raise ValueError("initialization_policy 不支持此执行路径；fresh 不可与父权重微调混用。")
    if policy == "fresh" and (not isinstance(order.get("order_id"), str) or not order["order_id"]):
        raise ValueError("fresh 必须绑定非空生产单 ID，不能用运行 ID 代替。")
    return policy


def execution_config_digest(profile, order):
    """Fresh orders cannot match another order's stage/epoch identity.

    Retries retain the same immutable order ID, so their own progress stays usable.
    Existing runtime_policy identities are unchanged; no training state is loaded here.
    """
    policy = validate_initialization(profile, order)
    payload = profile.graph.to_dict()
    if policy == "fresh":
        payload = {"contract": "fresh-order-initialization-v1", "order_id": order["order_id"],
                   "graph": payload}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
