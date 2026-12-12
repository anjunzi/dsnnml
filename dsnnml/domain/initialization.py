"""Order-scoped fresh initialization shared by admission and execution identity."""

from __future__ import annotations

import hashlib
import json

from dsnnml.domain.execution import ExecutionShape


def retraining_supported(profile=None):
    if profile is not None and profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
        return False  # This first image route supports newly submitted fresh orders only.
    if profile is not None and any(node.component in {"PODProjection", "PODIdentification"} for node in profile.graph.nodes):
        return False  # Model-driven construction, not fresh neural-network training.
    if profile is not None and profile.shape is ExecutionShape.SAC_SIMULATION:
        return len(profile.graph.nodes) == 1
    # CNN temporal fresh resets the trainable LSTM only. Its explicitly pinned
    # frozen encoder remains a required recipe input, not a recovery source.
    return True


def initialization_policies(profile=None):
    from dsnnml.domain.onnx_initialization import import_initialization_supported

    if profile is not None and profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
        return ["fresh"]
    policies = ["runtime_policy"]
    if retraining_supported(profile) and (profile is None or not any(
        "incremental" in node.parameters for node in profile.graph.nodes
    )):
        policies.append("fresh")
    if import_initialization_supported(profile):
        policies.append("import_onnx")
    return policies


def validate_initialization(profile, order):
    policy = order.get("initialization_policy", "runtime_policy")
    if policy == "import_onnx":
        from dsnnml.domain.onnx_initialization import plan_import_initialization

        plan_import_initialization(profile, order)
        return policy  # Structural validation only; service registry admission is separate.
    if "initialization_source" in order:
        raise ValueError("初始化来源必须使用import_onnx，不能忽略来源后按随机权重训练。")
    if policy not in initialization_policies(profile):
        raise ValueError("initialization_policy 不支持此执行路径；fresh 不可与父权重微调混用。")
    if policy == "fresh" and (not isinstance(order.get("order_id"), str) or not order["order_id"]):
        raise ValueError("fresh 必须绑定非空生产单 ID，不能用运行 ID 代替。")
    return policy


def validate_initialization_device(profile, order, device):
    """Fresh SAC has CPU-owned episode state; do not alter runtime-policy devices."""
    if order.get("initialization_policy") == "import_onnx" and device != "cpu":
        raise ValueError("ONNX导入初始化仅支持显式CPU。")
    if (profile.shape is ExecutionShape.SAC_SIMULATION
            and order.get("initialization_policy", "runtime_policy") == "fresh"
            and device != "cpu"):
        raise ValueError("SAC fresh/retrain 仅支持显式CPU；不能用GPU或auto初始化此恢复路径。")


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
    elif policy == "import_onnx":
        from dsnnml.domain.onnx_initialization import plan_import_initialization

        identity = plan_import_initialization(profile, order)
        payload = {"contract": "onnx-order-execution-v1", "graph": payload,
                   "initialization_sha256": identity["initialization_sha256"]}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
