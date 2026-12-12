"""Service-owned SAC candidate reservation, dispatch and direct retry."""

import hashlib
import uuid
from copy import deepcopy
from dataclasses import replace

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.sac_candidate_api import candidate_report
from dsnnml.service.sac_candidate_dispatch import dispatch_sac_candidate_node
from dsnnml.service.sac_candidate_order import CONTRACT, prepare_sac_candidate_order
from dsnnml.service.sac_runtime_preview import probe_sac_spawn_runtime, supports_sac_spawn_preview


def _supported(manager):
    if not supports_sac_spawn_preview(manager) or manager._compute_devices.resolve("cpu") != "cpu":
        raise CandidateParentError("SAC_CANDIDATE_NOT_AVAILABLE",
            "SAC候选需要默认thread管理器、默认节点spawn运行器与CPU；当前模式不可受理。", 409)


def submit(manager, parent_id, request, *, idempotency_key):
    """Fresh preflight, immutable reservation and ordinary owner-managed queue."""
    _supported(manager)
    parent = deepcopy(manager._orders.get_run_with_order(parent_id))
    runtime = []

    def probe():
        value = probe_sac_spawn_runtime()
        runtime.append(value)
        return value

    report = candidate_report(manager._orders, manager.jobs_dir, parent_id, request, runtime_probe=probe,
                              read_guard=manager.validate_storage_read)
    if not report["eligible"] or report["issues"] or len(runtime) != 1:
        raise CandidateParentError("SAC_CANDIDATE_PREFLIGHT_FAILED", "SAC候选预检未通过，没有登记或派发任务。", 409)
    if manager._orders.get_run_with_order(parent_id) != parent:
        raise ValueError("SAC parent changed during admission")
    prepared = prepare_sac_candidate_order(parent, request, report, runtime[0], idempotency_key=idempotency_key)
    order = prepared["order"]
    proposed = manager._new_submission_info(device="cpu", job_id=uuid.uuid4().hex[:12],
        delivery_options=deepcopy(order["delivery_options"]), production_order=order)
    proposed["internal_execution_contract"] = CONTRACT
    record, replayed = manager._orders.reserve(order=order, job_id=proposed["job_id"],
        request_fingerprint=prepared["reservation_fingerprint"], idempotency_key=prepared["reservation_key"],
        initial_run=proposed, authority_observations=(parent,))
    if replayed:
        existing = manager._orders.get_run(record["latest_job_id"])
        if existing is None or existing.get("internal_execution_contract") != CONTRACT:
            raise ValueError("SAC reservation has no matching owned Run")
        return existing, record["order"]["order_id"], True
    return manager._enqueue_run(proposed, order, reserved=True), order["order_id"], False


def execute(manager, ctx):
    """Owner finalization around the already guarded, read-only spawned node."""
    from dsnnml.service import ordinary_process_authority as ordinary
    from dsnnml.service.run_delivery import finalize_run_delivery

    _supported(manager)
    current = deepcopy(manager._orders.get_run_with_order(ctx.job_id))
    run, order = current["run"], current["order"]
    if (run.get("status") != "running" or run.get("internal_execution_contract") != CONTRACT
            or order != ctx.extra.get("production_order") or run.get("device") != ctx.device
            or run.get("delivery_options") != ctx.delivery_options):
        raise ValueError("SAC execution differs from admitted authority")
    ctx.cancellation_token.raise_if_requested("sac_candidate_dispatch")
    if run.get("source_job_id"):
        ordinary.require_dispatch(manager._orders, ctx.job_id)
    token = ordinary.begin(manager._orders, ctx.job_id, order, manager._execution_mode)
    enrolled = deepcopy(manager._orders.get_run_with_order(ctx.job_id))
    expected = deepcopy(current)
    expected["run"].update({ordinary.FIELD: enrolled["run"][ordinary.FIELD], ordinary.REQUIRED: True})
    try:
        if enrolled != expected:
            raise ValueError("SAC authority changed during launch enrollment")
        result = dispatch_sac_candidate_node(manager._orders, manager.jobs_dir, ctx.job_id,
                                             cancellation_token=ctx.cancellation_token,
                                             read_guard=manager.validate_storage_read,
                                             ordinary_token=token)
        ordinary.observe_invocation(manager._orders, enrolled, token)
    finally:
        ordinary.returned(token)
    ordinary.observe_invocation(manager._orders, enrolled, token, returned=True)
    if run.get("source_job_id"):
        ordinary.require_dispatch(manager._orders, ctx.job_id)
    # Compile the ordinary structural shape, then restore the exact candidate
    # graph in delivery metadata; never route it through ordinary training.
    raw = deepcopy(order["recipe_snapshot"])
    raw["nodes"][0]["parameters"].pop("incremental")
    clean = ModelGraph.from_dict(raw)
    profile = GraphExecutionProfile.compile(clean, ExecutionPlanner.build(clean))
    profile = replace(profile, graph=ModelGraph.from_dict(order["recipe_snapshot"]))
    return finalize_run_delivery(ctx, profile, dict(result.outputs["summary"]), "runtime_policy")


def prepare_retry(manager, source_id, *, idempotency_key, reason="", recovery_guards=None):
    """Read-only admission checks shared by retry preview and reservation."""
    from dsnnml.domain.sac_candidate_request import candidate_request_parameters
    from dsnnml.service.checkpoint_integrity import inspect_checkpoint
    from dsnnml.service.restart_stop_fence import require_unfenced
    from dsnnml.service.sac_candidate_order import _digest

    _supported(manager)
    if (not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 128
            or idempotency_key.strip() != idempotency_key or any(ord(c) < 32 for c in idempotency_key)
            or not isinstance(reason, str) or len(reason) > 500):
        raise ValueError("SAC retry requires a bounded explicit key and reason")
    source = deepcopy(manager._orders.get_run_with_order(source_id))
    if (not source or source["run"].get("status") != "failed"
            or source["run"].get("internal_execution_contract") != CONTRACT):
        raise ValueError("SAC retry requires a directly failed lifecycle-owned candidate")
    # This dedicated lifecycle bypasses JobManager's ordinary retry path.
    # Complete files cannot override a persisted negative restart observation.
    require_unfenced(manager._orders, source_id, source["order"], require_authority=True)
    checkpoint_root = manager._job_dir(source_id) / "checkpoints/in_progress"
    manager.validate_storage_read(checkpoint_root)
    order = source["order"]
    node = order["recipe_snapshot"]["nodes"][0]
    spec = node["parameters"]["incremental"]
    request = dict(schema_version="1.0", environment=order["data_bindings"][node["node_id"] + ".environment"],
                   parameters=candidate_request_parameters(node["parameters"]))
    parent = deepcopy(manager._orders.get_run_with_order(spec["parent_job_id"]))
    runtimes = []

    def probe():
        value = probe_sac_spawn_runtime()
        runtimes.append(value)
        return value

    report = candidate_report(manager._orders, manager.jobs_dir, spec["parent_job_id"], request, runtime_probe=probe,
                              read_guard=manager.validate_storage_read)
    if not report["eligible"] or len(runtimes) != 1:
        raise ValueError("SAC retry parent/data/runtime preview failed")
    expected = prepare_sac_candidate_order(parent, request, report, runtimes[0], idempotency_key="retry-reconstruction")["order"]
    expected["order_id"] = order["order_id"]
    if expected != order:
        raise ValueError("SAC retry immutable configuration changed")
    remaining = 64 * 1024 * 1024

    def consume(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise ValueError("SAC retry checkpoint byte budget exceeded")

    path, manifest, status = inspect_checkpoint(checkpoint_root,
        "SACAgent", node["node_id"], _digest({"contract": CONTRACT, "order": order}), consume=consume,
        read_guard=manager.validate_storage_read)
    if path is None or not isinstance(manifest, dict):
        raise ValueError("SAC retry requires direct complete episode: " + status)
    episode, steps = manifest.get("completed_epoch"), manifest.get("completed_batches")
    interval = node["parameters"].get("checkpoint_interval_steps", 0)
    if (type(episode) is not int or not 0 <= episode <= node["parameters"]["episodes"]
            or (interval and (type(steps) is not int or not 0 <= steps <= node["parameters"]["horizon"]
                or (episode == 0 and steps == 0) or (episode == node["parameters"]["episodes"] and steps != 0)))
            or (not interval and (episode == 0 or steps is not None))):
        raise ValueError("SAC retry requires valid complete episode/step counts")
    retry_id = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
    proposed = manager._new_submission_info(device="cpu", job_id=retry_id,
        delivery_options=deepcopy(order["delivery_options"]), production_order=order,
        lineage=dict(source_job_id=source_id, root_job_id=source["run"]["root_job_id"],
            attempt=source["run"]["attempt"] + 1, retry_reason=reason, retry_idempotency_key=idempotency_key,
            retry_request_fingerprint=_digest(dict(source_job_id=source_id, reason=reason))))
    proposed["internal_execution_contract"] = CONTRACT
    if (manager._orders.get_run_with_order(source_id) != source
            or manager._orders.get_run_with_order(spec["parent_job_id"]) != parent):
        raise ValueError("SAC retry authority changed during preview")
    guard = require_unfenced(manager._orders, source_id, order, require_authority=True)
    if guard["records"][0] != source:
        raise ValueError("SAC direct source changed during stop qualification")
    if recovery_guards is not None:
        recovery_guards.append(guard)
    return source, parent, proposed


def retry(manager, source_id, *, idempotency_key, reason=""):
    """Reserve a same-order direct retry only after complete-episode file checks."""
    guards = []
    source, parent, proposed = prepare_retry(manager, source_id, idempotency_key=idempotency_key,
                                             reason=reason, recovery_guards=guards)
    guard = guards[0]
    guard["recheck"]()
    existing, replayed = manager._orders.reserve_retry(source=source, initial_run=proposed,
        authority_observations=tuple(guard["records"][1:]), additional_authority_observations=(parent,),
        ordinary_recovery=guard["ordinary_recovery"])
    if existing.get("internal_execution_contract") != CONTRACT:
        raise ValueError("SAC retry identity has a different execution contract")
    return (existing if replayed else manager._enqueue_run(existing, source["order"], reserved=True)), replayed
