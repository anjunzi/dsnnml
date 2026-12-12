"""Controlled HTTP adapter for Joint candidates; not general graph admission."""

import hashlib
import sqlite3
import uuid
from contextlib import contextmanager
from copy import deepcopy

from dsnnml.domain.delivery import delivery_capability_for_profile
from dsnnml.domain.model_graph import ModelGraph, ProductionOrder
from dsnnml.service.candidate_parent import (
    CandidateParentError,
    candidate_recipe,
    inspect_candidate_parent,
)
from dsnnml.service.joint_candidate_admission import (
    _authority,
    _canonical,
    inspect_joint_candidate_retry,
    is_joint_order,
)
from dsnnml.service.joint_candidate_lifecycle import CONTRACT, _observe, _unchanged, available
from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError


def _require_available(manager):
    if not available(manager):
        raise CandidateParentError("JOINT_CANDIDATE_NOT_AVAILABLE",
            "Joint候选需要已配置的thread/process任务管理器和DefaultJobRunner（仅CPU，节点可spawn）；当前运行器不支持。", 409)


@contextmanager
def _errors(*, retry=False):
    """Never expose filesystem, database, tensor or raw ValueError text."""
    try:
        yield
    except CandidateParentError:
        raise
    except AuthorityChangedError as exc:
        raise CandidateParentError("JOINT_PARENT_AUTHORITY_INVALID", "Joint权威记录在受理期间变化，请重新检查后提交。", 409) from exc
    except OrderConflictError as exc:
        raise CandidateParentError("JOB_RETRY_CONFLICT" if retry else "ORDER_CONFLICT",
            "幂等请求或订单记录冲突；请沿用原请求，或核对记录后使用新幂等键。", 409) from exc
    except RuntimeError as exc:
        raise CandidateParentError("JOINT_CANDIDATE_REQUEST_FAILED",
            "Joint候选受理或派发未完成；已登记Run可能已标记失败，请使用相同幂等请求查询，勿自动更换键重训。", 409) from exc
    except (KeyError, TypeError, ValueError, OSError, RecursionError, sqlite3.DatabaseError) as exc:
        raise CandidateParentError("JOINT_CANDIDATE_RETRY_INVALID" if retry else "JOINT_CANDIDATE_ADMISSION_INVALID",
            "Joint权威订单、父制品、参数或直接恢复来源未通过受理检查；没有绕过检查启动训练。", 409) from exc


def handles(manager, job_id, *, candidate=False):
    with _errors(retry=candidate):
        record = manager._orders.get_run_with_order(job_id)
        return is_joint_order((record or {}).get("order"), candidate=candidate) or (
            (record or {}).get("run", {}).get("internal_execution_contract") == CONTRACT)


def submission_report(manager, job_id, report):
    """Add current server availability after the shared read-only checks.

    Internal/child reports intentionally never grant HTTP admission themselves.
    Rejected or incomplete reports are not promoted to conditional eligibility.
    """
    if report.get("submission_status") == "not_available" and report.get("eligible") and available(manager):
        report = deepcopy(report)
        try:
            with _errors():
                manager.joint_parent_authority_guard(manager.get(job_id))(force=True)
            report["submission_status"] = "conditional"
        except CandidateParentError as exc:
            report.update(eligible=False, observed_hashes={},
                issues=[{"code": exc.code, "description_zh": exc.message_zh}])
    return report


def create(manager, job_id, body):
    with _errors():
        _require_available(manager)
        parent = _authority(manager._orders, manager.jobs_dir, job_id, "succeeded",
                            read_guard=manager.validate_storage_read)
        requested = body.device or parent["run"].get("device", "cpu")
        if not isinstance(requested, str) or requested.strip().lower() != "cpu":
            raise CandidateParentError("COMPUTE_DEVICE_UNSUPPORTED", "Joint候选仅CPU；父为CUDA时须显式指定cpu，不自动降级。", 422)
        order, hashes = inspect_candidate_parent(parent["run"], manager.order_path(job_id),
            manager.model_path(job_id), allow_joint_preview=True)
        recipe = candidate_recipe(order, job_id, hashes, body.model_dump())
        node = recipe["nodes"][0]
        # Use the existing order serializer, but never the ordinary graph
        # compiler as an incremental admission shortcut. The lifecycle rechecks.
        candidate = ProductionOrder(order_id="po-" + uuid.uuid4().hex[:12], name="Incremental candidate of " + job_id,
            recipe_snapshot=ModelGraph.from_dict(recipe),
            data_bindings={node["node_id"] + ".training_data": deepcopy(body.artifact)}).to_dict()
        candidate.update(requested_delivery_format="onnx", initialization_policy="runtime_policy",
            delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
        profile, _, _, _ = joint_candidate_order_identity(candidate)
        _unchanged(manager, parent)
        info, oid, replayed = manager._submit_joint_candidate_order(candidate, idempotency_key=body.idempotency_key)
        return dict(order_id=oid, job_id=info["job_id"], status=info["status"], idempotent_replay=replayed,
            delivery_capability=delivery_capability_for_profile(profile).to_dict())


def _source(manager, job_id):
    source = manager._orders.get_run(job_id)
    if source is None or source.get("status") != "failed":
        raise CandidateParentError("JOB_NOT_RETRYABLE", "仅失败Joint候选可原样重试；不接受成功、取消或运行中任务。", 409)
    observed = _authority(manager._orders, manager.jobs_dir, job_id, "failed", read_guard=manager.validate_storage_read)
    if observed["run"].get("internal_execution_contract") != CONTRACT:
        raise CandidateParentError("JOINT_CANDIDATE_RETRY_INVALID", "来源不是经受理链路登记的Joint候选，不能直接重试。", 409)
    return observed


def retry(manager, job_id, body):
    with _errors(retry=True):
        _require_available(manager)
        _source(manager, job_id)
        return manager._retry_joint_candidate_order(job_id, idempotency_key=body.idempotency_key, reason=body.reason)


def retry_report(manager, job_id, body):
    """File-only Joint retry preview: no pt deserialization or reservation."""
    report = dict(schema_version="1.0", job_id=job_id, check_scope="retry_admission", eligible=False,
        checkpoint_eligibility="not_evaluated", checked=[], idempotent_replay=False,
        existing_job_id=None, resolved_device=None, issues=[],
        pending_checks=["snapshot_tensor_state", "data_artifacts", "optimizer_and_rng", "device_capacity", "actual_recovery"])
    try:
        with _errors(retry=True):
            _require_available(manager)
            source = _source(manager, job_id)
            parent = _observe(manager, source["order"])[0]
            inspect_joint_candidate_retry(manager._orders, manager.jobs_dir, job_id,
                                          read_guard=manager.validate_storage_read)
            if body.idempotency_key:
                retry_id = "retry-" + hashlib.sha256(f"{job_id}\0{body.idempotency_key}".encode()).hexdigest()[:20]
                existing = manager._orders.get_run(retry_id)
                fingerprint = hashlib.sha256(_canonical({"source_job_id": job_id, "reason": body.reason}).encode()).hexdigest()
                if existing is not None:
                    if (existing.get("source_job_id") != job_id or existing.get("retry_request_fingerprint") != fingerprint
                            or existing.get("order_id") != source["order"]["order_id"]
                            or existing.get("internal_execution_contract") != CONTRACT):
                        raise OrderConflictError("Joint retry identity differs")
                    report.update(idempotent_replay=True, existing_job_id=retry_id)
            _unchanged(manager, source)
            _unchanged(manager, parent)
            report.update(eligible=True, resolved_device="cpu", checkpoint_eligibility="not_fully_evaluated",
                checked=["failed_source", "idempotency", "order_snapshot", "parent_authority", "direct_complete_epoch_files"])
    except CandidateParentError as exc:
        report["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    return report
