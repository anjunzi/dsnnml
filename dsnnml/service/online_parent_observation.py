"""Bind read-only observations to service-selected candidate parent bytes.

This is provenance evidence, never candidate admission or prediction attestation.
"""

import hashlib
import json

from dsnnml.service.candidate_parent import (
    CandidateParentError,
    _read_file,
    inspect_candidate_parent,
)
from dsnnml.service.pod_projection_worker import observe_isolated


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _snapshot(manager, job_id):
    try:
        return _inspect_snapshot(manager, job_id)
    except CandidateParentError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父任务来源无法安全核对。", 409) from exc


def _inspect_snapshot(manager, job_id):
    parent = manager.get(job_id)
    if parent is None:
        raise CandidateParentError("JOB_NOT_FOUND", "父任务不存在。", 404)
    guard = manager.joint_parent_authority_guard(parent)
    guard()
    path = manager.order_path(job_id)
    before = _read_file(path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
    order, hashes = inspect_candidate_parent(parent, path, manager.model_path(job_id), allow_joint_preview=True)
    guard(force=any(n.get("component") == "JointTemporalField" for n in order["recipe_snapshot"]["nodes"]))
    if before != _read_file(path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING"):
        raise CandidateParentError("ONLINE_PARENT_CHANGED", "父配方在核对期间发生变化。", 409)
    return {"job_id": job_id, "run_state_sha256": _digest(parent),
            "order_snapshot_sha256": hashlib.sha256(before).hexdigest(), **hashes}


def assess_parent_observations(manager, job_id, body):
    """Resolve through manager, recheck after child assessment, do not trust IDs from a report."""
    initial = _snapshot(manager, job_id)
    if body["model"]["checksum"] != "sha256:" + initial["model_sha256"]:
        raise CandidateParentError("ONLINE_PARENT_MODEL_MISMATCH", "观测模型摘要与成功父任务的模型不一致。", 409)
    report = observe_isolated(body)
    if _snapshot(manager, job_id) != initial:
        raise CandidateParentError("ONLINE_PARENT_CHANGED", "父任务或制品在评估期间发生变化，请重新核对。", 409)
    # Preserve the original child-verified report identity before adding service evidence.
    report = dict(report)
    report["supplied_assessment_identity_sha256"] = report.pop("assessment_identity_sha256")
    report["contract"] = "online-parent-bound-observation-assessment-v1"
    report["parent_binding"] = {**initial, "verified": True,
        "scope": "service_run_and_current_candidate_parent_bytes",
        "candidate_admission_verified": False, "physical_output_contract_verified": False,
        "description_zh": "仅证明评估时服务内成功Run及当前父配方/快照/模型字节一致；不证明预测执行、物理轴、历史发布或候选可训练。"}
    report["assessment_identity_sha256"] = _digest(report)
    return report
