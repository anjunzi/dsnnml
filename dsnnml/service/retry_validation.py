"""Translate the shared retry preparation into a non-mutating admission report."""

import sqlite3


def retry_admission_report(job_id, prepare, *, checks=None):
    from dsnnml.service.compute_device import ComputeDeviceError
    from dsnnml.service.job_manager import (
        DMDRecoveryNotReadyError,
        HpoRecoveryNotReadyError,
        ImageRetryUnsupported,
        JobNotRetryableError,
        JointCandidateNotAvailableError,
        OnnxRecoveryNotReadyError,
        PODIdentificationRecoveryNotReadyError,
        PODProjectionRecoveryNotReadyError,
        PODRecoveryNotReadyError,
        RecoveryStopUnverifiedError,
        ROMRecoveryNotReadyError,
    )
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
        if not replayed and (checks or {}).get("pod_stopped_lineage"):
            report["checked"].extend(["pod_source_authority", "pod_stopped_lineage", "pod_launch_records"])
            report["pending_checks"] = ["data_artifacts", "completed_stage_integrity", "runtime_compatibility",
                                        "device_capacity", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("onnx_stopped_lineage"):
            report["checked"].extend(["onnx_source_authority", "onnx_stopped_lineage", "onnx_launch_records"])
            report["pending_checks"].append("execution_recheck")
        if not replayed and (checks or {}).get("ordinary_recorded_processes_stopped"):
            report["checked"].extend(["ordinary_source_authority", "ordinary_launch_records",
                                      "ordinary_recorded_processes_stopped"])
            report["pending_checks"].append("execution_recheck")
        if not replayed and (checks or {}).get("s3_pod_complete_stage"):
            report["checkpoint_eligibility"] = "not_fully_evaluated"
            report["checked"].extend(["s3_pod_direct_stage_identity", "s3_pod_bundle_integrity", "s3_pod_fitted_state"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("s3_dmd_complete_stage"):
            report["checkpoint_eligibility"] = "not_fully_evaluated"
            report["checked"].extend(["s3_dmd_direct_stage_identity", "s3_dmd_bundle_integrity", "s3_dmd_fitted_state"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("s3_rom_complete_stage"):
            report["checkpoint_eligibility"] = "not_fully_evaluated"
            report["checked"].extend(["s3_rom_direct_stage_identity", "s3_rom_bundle_integrity", "s3_rom_fitted_state"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("s3_rbf_complete_stage"):
            report["checked"].extend(["s3_rbf_direct_stage_identity", "s3_rbf_fitted_state",
                                      "s3_rbf_report_consistency", "s3_rbf_ancestor_stages"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("s3_projection_complete_stage"):
            report["checked"].extend(["s3_projection_complete_stage", "s3_projection_pinned_bundle",
                                      "s3_projection_report_consistency", "s3_projection_ancestor_stages"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("s3_identification_complete_stage"):
            report["checked"].extend(["s3_identification_complete_stage", "s3_identification_fitted_state",
                                      "s3_identification_report_consistency", "s3_identification_ancestor_stages"])
            report["pending_checks"] = ["data_artifacts", "execution_recheck", "actual_recovery"]
        if not replayed and (checks or {}).get("hpo_supervised_files"):
            report["checkpoint_eligibility"] = "not_fully_evaluated"
            report["checked"].extend(["hpo_source_authority", "owned_tree_exit",
                                      "checkpoint_integrity",
                                      "parallel_journal_checkpoint_binding" if (checks or {}).get("hpo_parallel")
                                      else "checkpoint_commit_window", "remaining_budget"])
            report["pending_checks"] = ["search_identity", "numerical_restore", "data_artifacts",
                                        "runtime_compatibility", "device_capacity", "execution_recheck",
                                        "actual_recovery"]
            if (checks or {}).get("hpo_numerical"):
                report["checked"].extend(["search_identity", "data_artifacts", "checkpoint_numerical_state"])
                report["pending_checks"] = ["runtime_compatibility", "device_capacity", "execution_recheck",
                                            "actual_recovery"]
    except HpoRecoveryNotReadyError as exc:
        code, message = exc.code, str(exc)
    except (PODRecoveryNotReadyError, DMDRecoveryNotReadyError, ROMRecoveryNotReadyError, PODProjectionRecoveryNotReadyError, PODIdentificationRecoveryNotReadyError, OnnxRecoveryNotReadyError, RecoveryStopUnverifiedError) as exc:
        code, message = exc.code, str(exc)
    except JointCandidateNotAvailableError:
        code, message = "JOINT_CANDIDATE_NOT_AVAILABLE", "Joint候选公开提交与重试尚未开放；文件预检不是运行许可。"
    except ImageRetryUnsupported as exc:
        code, message = exc.code, str(exc)
        report["pending_checks"] = []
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
