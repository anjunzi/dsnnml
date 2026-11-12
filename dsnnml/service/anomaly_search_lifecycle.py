"""JobManager public search admission and budgeted supervised recovery."""

import hashlib
import platform
import uuid
from copy import deepcopy

from dsnnml.service.anomaly_search_admission import reserve_anomaly_retry
from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.runner import DefaultJobRunner


def require_runtime(manager, node_id=None):
    """Reject unsupported supervision configuration before any admission writes.

    This is a configuration check, not proof that a future Job can be created.
    The executor must still establish and observe real process containment.
    """
    from dsnnml.service.node_executor_policy import NodeExecutorKind, NodeExecutorPolicy
    runner = manager._runner
    if (platform.system() != "Windows" or type(runner) is not DefaultJobRunner
            or manager._execution_mode != "thread" or not runner._enable_node_processes
            or type(runner._executor_policy) is not NodeExecutorPolicy
            or manager._compute_devices.resolve("cpu") != "cpu"):
        raise ValueError("Transformer search requires Windows owned-Job supervision and isolated default thread runner")
    policy = runner._executor_policy
    if ("TransformerAnomalyDetector" not in policy.process_components
            or (node_id is not None and policy.node_overrides.get(node_id) is NodeExecutorKind.INLINE)):
        raise ValueError("Transformer search node must use node_process supervision")


def submit(manager, order, *, idempotency_key):
    """Internal fresh-order admission; data preflight never performs training."""
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import validate_initialization
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph, TrainingMode
    from dsnnml.service.dataset_validation import validate_dataset_artifact
    require_runtime(manager)
    if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128:
        raise ValueError("Transformer search submission requires bounded idempotency key")
    order = deepcopy(order)
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    if (len(graph.nodes) != 1 or graph.nodes[0].component != "TransformerAnomalyDetector"
            or "hpo" not in graph.nodes[0].parameters or graph.training_mode is not TrainingMode.STAGED
            or order.get("requested_delivery_format") != "onnx"
            or order.get("delivery_options", {}) not in ({}, {"onnx_simplify": True, "fmu_readiness_check": True})
            or order.get("device", "cpu") != "cpu"):
        raise ValueError("Transformer search submission requires standalone CPU/ONNX search without delivery overrides")
    require_runtime(manager, graph.nodes[0].node_id)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    validate_initialization(profile, order)
    binding = ArtifactBindingSet.from_raw(graph, order["data_bindings"])
    artifact = binding.for_node(graph.nodes[0].node_id)["training_data"]
    if artifact.metadata.get("contract_id") != "window-anomaly-search-v1" or not artifact.checksum:
        raise ValueError("Transformer search requires explicit five-array contract and dataset checksum")
    options = order.get("delivery_options", {})
    fingerprint = manager._orders.request_fingerprint(order, device="cpu", delivery_options=options)
    existing = manager._orders.get(order["order_id"])
    if existing is None:
        report = validate_dataset_artifact("window-anomaly-search-v1", artifact.to_dict(), graph.nodes[0].parameters)
        if not report.valid:
            raise ValueError("Transformer search dataset preflight failed: " + "; ".join(item.message for item in report.findings))
    identifier = uuid.uuid4().hex[:12]
    initial = manager._new_submission_info(device="cpu", job_id=identifier, delivery_options=options, production_order=order)
    record, replayed = manager._orders.reserve(order=order, job_id=identifier, request_fingerprint=fingerprint,
        idempotency_key=idempotency_key, initial_run=initial)
    if replayed:
        return manager._orders.get_run(record["latest_job_id"]), record["order"]["order_id"], True
    return manager._enqueue_run(initial, order, reserved=True), order["order_id"], False


def retry(manager, source_id, *, idempotency_key, reason=""):
    """Reserve once before enqueue; unknown/crashed pending owners are not replayed.

    A repeated idempotent request returns the durable Run and never dispatches
    it again. Unknown started owners stay fenced; proven unstarted gates close.
    Caller holds JobManager's retry lock throughout this operation.
    """
    require_runtime(manager)
    if (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128
            or not isinstance(reason, str) or len(reason) > 512):
        raise ValueError("Transformer retry requires bounded idempotency key and reason")
    source = manager._orders.get_run_with_order(source_id)
    if source is None:
        raise KeyError(source_id)
    order, run = source["order"], source["run"]
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    if (len(nodes) != 1 or nodes[0].get("component") != "TransformerAnomalyDetector"
            or "hpo" not in nodes[0].get("parameters", {}) or run.get("status") != "failed"
            or run.get("device") != "cpu" or order.get("requested_delivery_format") != "onnx"):
        raise ValueError("Transformer retry requires failed standalone CPU/ONNX search")
    require_runtime(manager, nodes[0]["node_id"])
    identifier = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
    info = manager._new_submission_info(device="cpu", job_id=identifier,
        delivery_options=order.get("delivery_options", {}), production_order=order,
        lineage=dict(source_job_id=source_id, root_job_id=run["root_job_id"], attempt=run["attempt"] + 1,
            retry_reason=reason, retry_idempotency_key=idempotency_key,
            retry_request_fingerprint=_fingerprint({"source_job_id": source_id, "reason": reason})))
    admitted = reserve_anomaly_retry(manager._orders, manager.jobs_dir, source_id, info)
    if admitted["replayed"]:
        return admitted["run"], True
    return manager._enqueue_run(admitted["run"], order, reserved=True), False
