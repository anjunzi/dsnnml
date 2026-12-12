"""Internal CPU Joint lifecycle, not a public API or general admission bypass.

Reuse the bounded numerical preview, SQLite reservations, JobManager dispatch
and existing node Worker. Files remain outside database locks and are rechecked
at execution. Whole-Run isolation reuses the owner supervisor; children only
observe authority and execute algorithms, never persist control-plane state.
"""

import hashlib
import uuid
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.joint_incremental import validate_frozen_joint_recipe
from dsnnml.service.candidate_parent import CandidateParentError, inspect_candidate_parent
from dsnnml.service.candidate_validation import candidate_validation_report
from dsnnml.service.joint_candidate_admission import (
    _authority,
    _canonical,
    inspect_joint_candidate_retry,
    joint_parent_authority_guard,
)
from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity
from dsnnml.service.joint_parent_contract import CONTRACT
from dsnnml.service.order_repository import (
    AuthorityChangedError,
    OrderConflictError,
    ReadOnlyRunRepository,
)
from dsnnml.service.runner import DefaultJobRunner


def available(manager):
    return isinstance(manager._runner, DefaultJobRunner) and (
        manager._execution_mode == "thread"
        or manager._execution_mode == "process" and manager._mp_context is not None)


def _supported(manager):
    if not available(manager):
        raise ValueError("internal Joint lifecycle requires a configured thread/process JobManager and DefaultJobRunner")
    if manager._compute_devices.resolve("cpu") != "cpu":
        raise ValueError("internal Joint lifecycle requires explicit CPU admission")


def _observe(manager, order):
    profile, artifact, _, _ = joint_candidate_order_identity(order)
    spec = profile.graph.nodes[0].parameters["incremental"]
    parent = _authority(manager._orders, manager.jobs_dir, spec["parent_job_id"], "succeeded",
                        read_guard=manager.validate_storage_read)
    _, budget, _ = validate_frozen_joint_recipe(parent["order"]["recipe_snapshot"], order["recipe_snapshot"])
    root = Path(manager.jobs_dir).absolute() / spec["parent_job_id"]
    _, hashes = inspect_candidate_parent(parent["run"], root / "order.json", root / "onnx/blackbox_step.onnx",
        allow_joint_preview=True)
    if any(hashes[key] != spec[key] for key in ("checkpoint_sha256", "model_sha256")):
        raise ValueError("Joint parent artifacts differ from the immutable candidate order")
    return parent, artifact, budget, spec


def _unchanged(manager, observed):
    actual = _authority(manager._orders, manager.jobs_dir, observed["run"]["job_id"], observed["run"]["status"],
                        read_guard=manager.validate_storage_read)
    if _canonical(actual) != _canonical(observed):
        raise AuthorityChangedError("Joint authority changed during admission")


def _preflight(manager, order):
    from dsnnml.service.schemas import IncrementalCandidateSubmit

    parent, artifact, budget, spec = _observe(manager, order)
    root = Path(manager.jobs_dir).absolute() / spec["parent_job_id"]
    budget = dict(budget)
    if "checkpoint_interval_batches" in budget:
        budget["joint_checkpoint_interval_batches"] = budget.pop("checkpoint_interval_batches")
    body = IncrementalCandidateSubmit(artifact=artifact.to_dict(), reason=spec["reason"], device="cpu",
        assessment=spec.get("assessment"), **budget)
    report = candidate_validation_report(parent["run"], root / "order.json", root / "onnx/blackbox_step.onnx",
        body.model_dump(), authority_check=joint_parent_authority_guard(
            manager._orders, manager.jobs_dir, parent["run"], read_guard=manager.validate_storage_read))
    # Child previews never grant admission. Only the HTTP adapter promotes a
    # supported authoritative observation; reports are never accepted as input.
    if (not report["eligible"] or report["submission_status"] != "not_available"
            or report["resolved_device"] != "cpu" or report["issues"]):
        raise CandidateParentError("JOINT_CANDIDATE_PREFLIGHT_FAILED", "Joint候选数值/数据预检未通过；没有登记或入队。", 409)
    if any(report["observed_hashes"].get(key) != spec[key] for key in ("checkpoint_sha256", "model_sha256")):
        raise ValueError("Joint parent hashes changed during numerical preflight")
    _unchanged(manager, parent)
    return parent


def _info(manager, order, job_id, lineage=None):
    info = manager._new_submission_info(device="cpu", job_id=job_id,
        delivery_options=deepcopy(order.get("delivery_options", {})), production_order=order, lineage=lineage)
    info["internal_execution_contract"] = CONTRACT
    return info


def submit(manager, order, *, idempotency_key=None):
    _supported(manager)
    order = deepcopy(order)
    parent = _preflight(manager, order)
    proposed = _info(manager, order, uuid.uuid4().hex[:12])
    fingerprint = manager._orders.request_fingerprint(order, device="cpu", delivery_options=proposed["delivery_options"])
    record, replayed = manager._orders.reserve(order=order, job_id=proposed["job_id"],
        request_fingerprint=fingerprint, idempotency_key=idempotency_key, initial_run=proposed,
        authority_observations=(parent,))
    if replayed:
        existing = manager._orders.get_run(record["latest_job_id"])
        if existing is None or existing.get("internal_execution_contract") != CONTRACT:
            raise OrderConflictError("Joint reservation references a missing or differently admitted Run")
        return existing, record["order"]["order_id"], True
    return manager._enqueue_run(proposed, order, reserved=True), order["order_id"], False


def retry(manager, source_job_id, *, idempotency_key=None, reason=""):
    _supported(manager)
    source = _authority(manager._orders, manager.jobs_dir, source_job_id, "failed",
                        read_guard=manager.validate_storage_read)
    if source["run"].get("internal_execution_contract") != CONTRACT:
        raise ValueError("Joint retry requires a lifecycle-admitted direct failed Run")
    order = deepcopy(source["order"])
    parent = _preflight(manager, order)
    inspect_joint_candidate_retry(manager._orders, manager.jobs_dir, source_job_id,
                                  read_guard=manager.validate_storage_read)
    _unchanged(manager, source)
    _unchanged(manager, parent)
    if not isinstance(reason, str) or idempotency_key is not None and not isinstance(idempotency_key, str):
        raise ValueError("Joint retry reason/key must be strings")
    job_id = ("retry-" + hashlib.sha256(f"{source_job_id}\0{idempotency_key}".encode()).hexdigest()[:20]
        if idempotency_key else uuid.uuid4().hex[:12])
    previous = source["run"]
    proposed = _info(manager, order, job_id, {
        "source_job_id": source_job_id, "root_job_id": previous["root_job_id"], "attempt": previous["attempt"] + 1,
        "retry_reason": reason, "retry_idempotency_key": idempotency_key or "",
        "retry_request_fingerprint": hashlib.sha256(_canonical({"source_job_id": source_job_id, "reason": reason}).encode()).hexdigest(),
    })
    if previous.get("restart") is not None:
        proposed.update(restart=deepcopy(previous["restart"]),
            restart_request_fingerprint=previous.get("restart_request_fingerprint"))
    current, replayed = manager._orders.reserve_retry(source=source, initial_run=proposed, authority_observations=(parent,))
    if (current.get("internal_execution_contract") != CONTRACT
            or current.get("restart") != proposed.get("restart")
            or current.get("restart_request_fingerprint") != proposed.get("restart_request_fingerprint")):
        raise OrderConflictError("Joint retry reservation has a different execution contract")
    return (current if replayed else manager._enqueue_run(current, order, reserved=True)), replayed


class _ChildAuthority:
    """Only the reads needed by execution guards; no JobManager in the child."""

    def __init__(self, jobs_dir, db_path):
        self.jobs_dir = Path(jobs_dir)
        self._orders = ReadOnlyRunRepository(db_path)

    def _job_dir(self, job_id):
        return self.jobs_dir / job_id

    def validate_storage_read(self, path):
        # No trusted maintainer identity is transported to this child. Do not
        # inherit the owner's enrolled-root exemption or manufacture a session.
        from dsnnml.inference.storage_scope import require_independent_path

        require_independent_path(path)


class _IsolatedJointRunner:
    """Picklable internal dispatch, not a request-selectable execution flag."""

    def __init__(self, runner, jobs_dir, db_path):
        self.runner, self.jobs_dir, self.db_path = runner, jobs_dir, db_path

    def __call__(self, ctx):
        return _checked_execution(_ChildAuthority(self.jobs_dir, self.db_path), ctx,
            self.runner._run_joint_candidate_order)


def execute(manager, ctx):
    """Owner and isolated child both recheck Run/order/parent/direct sources."""
    _supported(manager)
    if manager._execution_mode == "process":
        runner = _IsolatedJointRunner(manager._runner, manager.jobs_dir, manager._orders.db_path)
        def invoke(context):
            return manager._invoke_isolated_runner(context, runner=runner)
    else:
        invoke = manager._runner._run_joint_candidate_order
    try:
        return _checked_execution(manager, ctx, invoke)
    except CancellationRequested:
        raise
    except Exception:
        # A canceling authority is not a failed algorithm admission.
        ctx.cancellation_token.raise_if_requested("joint_candidate_owner_recheck")
        raise


def _checked_execution(manager, ctx, invoke):
    ctx.cancellation_token.raise_if_requested("joint_candidate_admission_recheck")
    current = _authority(manager._orders, manager.jobs_dir, ctx.job_id, "running", read_guard=manager.validate_storage_read)
    order = current["order"]
    run = current["run"]
    if (run.get("internal_execution_contract") != CONTRACT or run.get("device") != "cpu"
            or _canonical(order) != _canonical(ctx.extra["production_order"])
            or run.get("delivery_options") != ctx.delivery_options):
        raise ValueError("Joint queued execution differs from its authoritative admission")
    parent, _, _, _ = _observe(manager, order)
    from dsnnml.service.joint_candidate_restart import execution_source

    restart_origin = execution_source(manager, run, order)
    if restart_origin is not None:
        ctx.extra["joint_restart"] = deepcopy(run["restart"])
    source_id = run.get("source_job_id", "")
    expected_sources = [(source_id, manager._job_dir(source_id))] if source_id else []
    if ctx.extra.get("run_resume_sources") != expected_sources:
        raise ValueError("Joint execution retry source differs from admitted lineage")
    if source_id:
        source = _authority(manager._orders, manager.jobs_dir, source_id, "failed", read_guard=manager.validate_storage_read)
        if (source["run"].get("internal_execution_contract") != CONTRACT
                or _canonical(source["order"]) != _canonical(order)
                or run.get("root_job_id") != source["run"].get("root_job_id")
                or run.get("attempt") != source["run"].get("attempt", 0) + 1):
            raise ValueError("Joint direct retry authority differs from its admission")
        inspect_joint_candidate_retry(manager._orders, manager.jobs_dir, source_id, read_guard=manager.validate_storage_read)
        _unchanged(manager, source)
    _unchanged(manager, parent)
    _unchanged(manager, current)
    ctx.cancellation_token.raise_if_requested("joint_candidate_admission_recheck")
    # The existing worker rechecks numerical parent/data and payload ownership,
    # optimizer/RNG. A passed file check never bypasses that work.
    result = invoke(ctx)
    ctx.cancellation_token.raise_if_requested("joint_candidate_result_recheck")
    if restart_origin is not None:
        execution_source(manager, run, order)
        _unchanged(manager, restart_origin)
    _unchanged(manager, parent)
    if source_id:
        _unchanged(manager, source)
    _unchanged(manager, current)
    return result
