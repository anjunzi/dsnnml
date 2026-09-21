"""Translate the shared retry preparation into a non-mutating admission report."""

import sqlite3


def retry_admission_report(job_id, prepare):
    from dsnnml.service.compute_device import ComputeDeviceError
    from dsnnml.service.job_manager import JobNotRetryableError
    from dsnnml.service.order_repository import OrderConflictError

    report = {"schema_version": "1.0", "job_id": job_id, "check_scope": "retry_admission",
              "eligible": False, "checkpoint_eligibility": "not_evaluated", "checked": [],
              "idempotent_replay": False, "existing_job_id": None, "resolved_device": None,
              "pending_checks": ["checkpoint_integrity", "data_artifacts", "runtime_compatibility",
                                 "device_capacity", "actual_recovery"], "issues": []}
    try:
        info, replayed, _order = prepare()
        report.update(eligible=True, idempotent_replay=replayed,
                      existing_job_id=info["job_id"] if replayed else None,
                      resolved_device=info["device"])
        report["checked"] = ["failed_source", "idempotency"] if replayed else [
            "failed_source", "idempotency", "order_snapshot", "device_admission", "production_graph",
        ]
    except JobNotRetryableError:
        code, message = "JOB_NOT_RETRYABLE", "仅失败任务可原样重试；成功、取消或运行中任务不可直接重试。"
    except OrderConflictError:
        code, message = "JOB_RETRY_CONFLICT", "幂等键已用于不同的重试请求；请沿用原请求或更换键。"
    except FileNotFoundError:
        code, message = "RETRY_SNAPSHOT_UNAVAILABLE", "原生产单快照缺失，无法准备重试。"
    except ComputeDeviceError as exc:
        code, message = exc.code, "原任务设备未通过当前准入检查；不会通过重试更改设备或自动降级。"
    except (KeyError, TypeError, ValueError, OSError, sqlite3.DatabaseError):
        code, message = "RETRY_CONFIGURATION_INVALID", "原任务订单或图配置无法通过当前重试受理检查。"
    else:
        return report
    report["issues"] = [{"code": code, "description_zh": message}]
    return report
