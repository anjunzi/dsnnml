"""Dedicated SAC HTTP adapter; ordinary incremental graph admission stays closed."""

import sqlite3
from contextlib import contextmanager
from copy import deepcopy

from dsnnml.domain.delivery import delivery_capability_for_profile
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError
from dsnnml.service.sac_candidate_order import CONTRACT
from dsnnml.service.sac_candidate_parent_contract import parent_training_parameters
from dsnnml.service.sac_runtime_preview import supports_sac_spawn_preview


@contextmanager
def _errors(*, retry=False):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError

    try:
        yield
    except CandidateParentError:
        raise
    except RecoveryStopUnverifiedError as exc:
        raise CandidateParentError(exc.code,
            "原任务或恢复祖先缺少可信停止凭据；拒绝恢复，不自动重新训练。", 409) from exc
    except AuthorityChangedError as exc:
        raise CandidateParentError("SAC_AUTHORITY_CHANGED", "SAC权威记录已变化，请重新预检后提交。", 409) from exc
    except OrderConflictError as exc:
        raise CandidateParentError("JOB_RETRY_CONFLICT" if retry else "ORDER_CONFLICT",
            "幂等键已用于不同请求，请核对原请求；不会覆盖已有任务。", 409) from exc
    except RuntimeError as exc:
        raise CandidateParentError("SAC_CANDIDATE_REQUEST_FAILED",
            "SAC受理或派发未完成；可能已登记失败Run，请沿用相同幂等请求查询，勿自动更换键重训。", 409) from exc
    except (KeyError, TypeError, ValueError, OSError, RecursionError, sqlite3.DatabaseError) as exc:
        raise CandidateParentError("SAC_CANDIDATE_RETRY_INVALID" if retry else "SAC_CANDIDATE_ADMISSION_INVALID",
            "SAC父模型、数据、配置或直接恢复来源未通过检查；不会绕过检查启动训练。", 409) from exc


def handles(manager, job_id):
    with _errors(retry=True):
        record = manager._orders.get_run_with_order(job_id)
        return (record or {}).get("run", {}).get("internal_execution_contract") == CONTRACT


def submission_report(manager, report):
    result = deepcopy(report)
    if (result.get("eligible") and not result.get("issues") and supports_sac_spawn_preview(manager)
            and (result.get("check_scope") == "sac_parent_numerical"
                 or "sac_spawn_startup_runtime" in result.get("checked", []))):
        result["submission_status"] = "conditional"
    return result


def create(manager, job_id, body):
    with _errors():
        # Compute the declaration before registration, never fail on a new Run
        # merely because response metadata could not be constructed.
        parent = manager._orders.get_run_with_order(job_id)
        raw = deepcopy(parent["order"]["recipe_snapshot"])
        raw["nodes"][0]["parameters"] = parent_training_parameters(parent["order"])
        graph = ModelGraph.from_dict(raw)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        capability = delivery_capability_for_profile(profile).to_dict()
        # This dedicated lifecycle is narrower than an ordinary preset Run.
        capability.update(downloadable_formats=["onnx"], deployable_formats=["onnx"],
                          readiness_checks=[], planned_formats=[], notes=[
                              "Controlled SAC candidates are CPU/ONNX only; no inherited FMU capability.",
                              "A candidate is not automatic production or safety approval."])
        request = body.model_dump(exclude={"idempotency_key"}, exclude_none=True)
        info, order_id, replayed = manager._submit_sac_candidate(job_id, request, idempotency_key=body.idempotency_key)
        return dict(order_id=order_id, job_id=info["job_id"], status=info["status"],
                    idempotent_replay=replayed, delivery_capability=capability)


def retry(manager, job_id, body):
    with _errors(retry=True):
        return manager._retry_sac_candidate(job_id, idempotency_key=body.idempotency_key, reason=body.reason)


def retry_report(manager, job_id, body):
    from dsnnml.service.sac_candidate_lifecycle import prepare_retry

    report = dict(schema_version="1.0", job_id=job_id, check_scope="retry_admission", eligible=False,
        checkpoint_eligibility="not_evaluated", checked=[], idempotent_replay=False,
        existing_job_id=None, resolved_device=None, issues=[],
        pending_checks=["snapshot_tensor_state", "optimizer_and_rng", "device_capacity", "actual_recovery"])
    try:
        with _errors(retry=True), manager._retry_lock:
            source, _, proposed = prepare_retry(manager, job_id, idempotency_key=body.idempotency_key, reason=body.reason)
            existing = manager._orders.get_run_with_order(proposed["job_id"])
            if existing is not None:
                fields = ("order_id", "source_job_id", "root_job_id", "attempt", "device", "delivery_options",
                          "retry_reason", "retry_idempotency_key", "retry_request_fingerprint", "internal_execution_contract")
                if (existing["order"] != source["order"]
                        or any(existing["run"].get(key) != proposed.get(key) for key in fields)):
                    raise OrderConflictError("SAC retry identity differs")
                report.update(idempotent_replay=True, existing_job_id=proposed["job_id"])
            report.update(eligible=True, checkpoint_eligibility="not_fully_evaluated", resolved_device="cpu",
                checked=["failed_source", "idempotency", "order_snapshot", "parent_numerical_and_data",
                         "spawn_runtime", "direct_complete_episode_files"])
    except CandidateParentError as exc:
        report["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    return report
