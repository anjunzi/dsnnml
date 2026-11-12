"""Prepare an explicitly requested, freshly reviewed CNN candidate."""

import copy

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_candidate_review import (
    _saved_order,
    numeric_mapping_request,
    review_candidate,
)
from dsnnml.service.online_parent_observation import _snapshot
from dsnnml.service.schemas import IncrementalCandidateSubmit


def prepare_reviewed_candidate(manager, job_id, body):
    review_body = body.review.model_dump()
    key = review_body["candidate"].get("idempotency_key")
    if not isinstance(key, str) or not key.strip() or key != key.strip():
        raise CandidateParentError("ONLINE_CANDIDATE_IDEMPOTENCY_REQUIRED", "审查绑定的候选提交必须提供非空幂等键，并在审查时固定。", 422)
    report = review_candidate(manager, job_id, review_body)
    if report["status"] != "review_required":
        raise CandidateParentError("ONLINE_CANDIDATE_REVIEW_INCOMPLETE", "观测标签、父历史或候选预检不足，不能从此入口提交。", 409)
    if report["review_identity_sha256"] != body.expected_review_sha256:
        raise CandidateParentError("ONLINE_CANDIDATE_REVIEW_CHANGED", "审查结果与确认的摘要不同，请重新审查确认。", 409)
    binding = report["observation"]["parent_binding"]
    candidate = copy.deepcopy(review_body["candidate"])
    metadata = candidate["artifact"].setdefault("metadata", {})
    if "online_review_receipt" in metadata:
        raise CandidateParentError("ONLINE_CANDIDATE_RECEIPT_RESERVED", "此入口的审查记录由服务生成，请勿预填。", 422)
    # Audit metadata is not an authorization token. Other APIs may carry arbitrary
    # metadata; no consumer may treat this field alone as verified admission.
    metadata["online_review_receipt"] = {
        "contract": "online-cnn-review-receipt-v1", "review_sha256": report["review_identity_sha256"],
        "request_sha256": report["request_sha256"], "parent_order_sha256": report["parent_order_sha256"],
        "parent_history": report["parent_history"],
        "numeric_mapping": report["numeric_mapping"],
        "source_independence_verified": False, "numeric_mapping_verified": True,
        "numeric_mapping_scope": "float32_rows_and_cpu_prediction_reproduction",
        "auto_publish": False, "scope": "audit_only_not_authorization"}
    expected = {key: binding[key] for key in ("job_id", "run_state_sha256", "order_snapshot_sha256",
                                            "checkpoint_sha256", "model_sha256")}
    expected["history"] = report["parent_history"]
    try:
        parameters = _saved_order(manager, job_id)[1]["parameters"]
        expected["numeric_body"] = numeric_mapping_request(review_body, parameters, report["declared_evidence"]["mapping"])
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise CandidateParentError("ONLINE_PARENT_CHANGED", "准备受理时父订单已变化，未创建候选。", 409) from exc
    expected["numeric_report"] = report["numeric_mapping"]
    if review_body.get("input_drift") is not None:
        try:
            order, node = _saved_order(manager, job_id)
            expected["drift_body"] = dict(review_body["input_drift"], parameters=node["parameters"],
                reference_data=order["data_bindings"][node["node_id"] + ".training_data"])
            expected["drift_report"] = report["input_drift"]["binding_report"]
            metadata["online_review_receipt"]["input_drift"] = report["input_drift"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CandidateParentError("ONLINE_PARENT_CHANGED", "准备漂移受理证据时父订单已变化，未创建候选。", 409) from exc
    return IncrementalCandidateSubmit(**candidate), expected


def recheck_reviewed_parent(manager, job_id, expected, hashes):
    if (_snapshot(manager, job_id) != {key: value for key, value in expected.items()
                                     if key not in {"history", "numeric_body", "numeric_report", "drift_body", "drift_report"}}
            or any(hashes[key] != expected[key] for key in ("checkpoint_sha256", "model_sha256"))):
        raise CandidateParentError("ONLINE_PARENT_CHANGED", "受理前父来源已变化，未创建候选。", 409)
    from dsnnml.service.online_parent_history import verify_history

    verify_history(manager, expected["history"])
    recheck_reviewed_data(expected["numeric_body"], expected["numeric_report"])
    if "drift_body" in expected:
        recheck_reviewed_drift(expected["drift_body"], expected["drift_report"])


def recheck_reviewed_drift(body, report):
    from dsnnml.service.online_cnn_drift import verify_binding_report

    try:
        verify_binding_report(body, report)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CandidateParentError("ONLINE_REVIEWED_DATA_CHANGED", "受理前漂移数据或映射证据已变化，未创建候选。", 409) from exc


def recheck_reviewed_data(body, report):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.candidate_assessment import _digest
    from dsnnml.service.online_cnn_mapping import verify_mapping_report

    try:
        verify_mapping_report(body, report)
        retention = ArtifactRef.from_value(body["candidate"]["assessment"]["retention_data"])
        path = retention.local_path(verify_checksum=False)
        if path is None or _digest(path, lambda point: None) != retention.checksum[7:].lower():
            raise ValueError("retention source changed")
        if body["candidate"].get("cnn_ewc") is not None:
            old = ArtifactRef.from_value(body["candidate"]["cnn_ewc"]["old_training_data"])
            path = old.local_path(verify_checksum=False)
            if path is None or _digest(path, lambda point: None) != old.checksum[7:].lower():
                raise ValueError("EWC old training source changed")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CandidateParentError("ONLINE_REVIEWED_DATA_CHANGED", "受理前审查涉及的数据或数值证据已变化，未创建候选。", 409) from exc
