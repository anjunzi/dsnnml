"""Controlled CNN recovery lifecycle; registration precedes queue submission."""

import hashlib

from dsnnml.service.cnn_control_retry_admission import prepare_control_retry_admission
from dsnnml.service.cnn_control_retry_claim import FIELD
from dsnnml.service.order_repository import OrderConflictError, _fingerprint


def prepare(manager, source_id, *, idempotency_key, reason=""):
    """Called under the manager retry lock; durable replay never enqueues again.

    A pending/failed existing attempt is not implicitly relaunched or released.
    The stage independently revalidates persisted evidence before reservation.
    """
    if (not isinstance(idempotency_key, str) or not idempotency_key.strip()
            or len(idempotency_key) > 128 or not isinstance(reason, str) or len(reason) > 500):
        raise ValueError("CNN control retry requires bounded idempotency key and reason")
    source = manager._orders.get_run_with_order(source_id)
    if source is None:
        raise KeyError(source_id)
    run, order = source["run"], source["order"]
    if "training_control" not in order or run.get("status") != "failed":
        raise ValueError("CNN control retry requires a failed controlled source")
    identifier = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
    fingerprint = _fingerprint({"source_job_id": source_id, "reason": reason})
    existing = manager._orders.get_run_with_order(identifier)
    if existing is not None:
        value = existing["run"]
        claim = value.get(FIELD)
        if (existing["order"] != order or value.get("source_job_id") != source_id
                or value.get("retry_request_fingerprint") != fingerprint
                or value.get("retry_idempotency_key") != idempotency_key
                or not isinstance(claim, dict) or claim.get("attempt_run_id") != identifier
                or claim.get("source_run_id") != source_id or claim.get("root_run_id") != run.get("root_job_id")):
            raise OrderConflictError("CNN control retry idempotency identity differs")
        return value, True, order, None
    manager._check_control_admission(order, run.get("device"))
    manager._validate_production_order(order)
    guard = prepare_control_retry_admission(manager._orders, source_id, manager._cnn_control_config)
    if guard["records"][0] != source:
        raise OrderConflictError("CNN control source changed during retry admission")
    from dsnnml.service.cnn_control_retry_claim import require_unbranched_order

    # Read-only preview checks known conflicts; registration checks again under
    # BEGIN IMMEDIATE so two concurrent previews cannot create two branches.
    with manager._orders._connect() as connection:
        require_unbranched_order(connection, guard["records"])
    info = manager._new_submission_info(device=run["device"], job_id=identifier,
        delivery_options=run.get("delivery_options", {}), production_order=order,
        lineage={"source_job_id": source_id, "root_job_id": run["root_job_id"], "attempt": run["attempt"] + 1,
            "retry_reason": reason, "retry_idempotency_key": idempotency_key,
            "retry_request_fingerprint": fingerprint})
    guard["recheck"]()
    return info, False, order, guard


def retry(manager, source_id, *, idempotency_key, reason=""):
    info, replayed, order, guard = prepare(manager, source_id, idempotency_key=idempotency_key, reason=reason)
    if replayed:
        return info, True
    guard["recheck"]()
    registered, replayed = manager._orders.reserve_retry(source=guard["records"][0], initial_run=info,
        authority_observations=tuple(guard["records"][1:]), control_recovery=guard)
    if replayed:
        return registered, True
    return manager._enqueue_run(registered, order, reserved=True), False


def report(manager, source_id, *, idempotency_key, reason=""):
    """Use the same preparation without registration; reports are not permits."""
    from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
    from dsnnml.service.retry_validation import retry_admission_report

    checks = {}
    def observe():
        try:
            info, replayed, order, guard = prepare(manager, source_id, idempotency_key=idempotency_key, reason=reason)
        except (TimeoutError, PreviewOwnershipUnknown) as exc:
            raise ValueError("control preview did not establish readiness") from exc
        if guard is not None:
            checks["cnn_control"] = True
        return info, replayed, order
    value = retry_admission_report(source_id, observe, checks=checks)
    if value["eligible"] and checks:
        value["checkpoint_eligibility"] = "not_fully_evaluated"
        value["checked"].extend(["control_source_authority", "owned_tree_exit", "checkpoint_integrity",
                                "checkpoint_numerical_state", "maintainer_qualification", "remaining_budget"])
        value["pending_checks"] = ["atomic_registration", "execution_recheck", "actual_recovery"]
    if value["issues"] and value["issues"][0]["code"] == "RETRY_CONFIGURATION_INVALID":
        value["issues"] = [{"code": "CNN_CONTROL_RECOVERY_NOT_READY",
            "description_zh": "受控CNN恢复未通过幂等键、来源、资格、检查点或剩余预算检查；未创建任务。"}]
    if value["issues"] and value["issues"][0]["code"] == "JOB_RETRY_CONFLICT":
        value["issues"][0]["description_zh"] = "幂等请求不一致或该恢复链已登记后继任务；沿用原键查询，不能换键绕过占用。"
    return value
