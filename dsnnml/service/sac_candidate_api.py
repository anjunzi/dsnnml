"""Read-only SAC observations; HTTP availability is added by sac_candidate_http."""

import sqlite3

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.sac_parent_preview import sac_parent_preview


def candidate_report(repository, jobs_root, job_id, request, *, runtime_probe=None, read_guard=None):
    """Combined parent/data observation; actual Worker compatibility is pending."""
    report = {"schema_version": "1.0", "job_id": job_id,
        "check_scope": "candidate_files_and_configuration", "eligible": False,
        "submission_status": "not_available", "checked": [], "observed_hashes": {}, "issues": [],
        "pending_checks": ["sac_candidate_runtime_compatibility", "sac_candidate_order_admission",
                           "device_capacity", "onnx_execution", "training_and_quality",
                           "data_provenance_and_release_approval"]}
    try:
        original = repository.get_run_with_order(job_id)
        result = sac_parent_preview(repository, jobs_root, job_id, candidate_request=request, read_guard=read_guard)
        report["observed_hashes"] = {**result["artifact_sha256"],
            "environment": result["environment_sha256"], "selected_content": result["selected_content_sha256"],
            "control_semantics": result["control_semantics_sha256"],
            "candidate_environment": result["candidate"]["candidate_environment_sha256"]}
        report["checked"] = ["sac_parent_authority", "sac_parent_numerical", "sac_candidate_parameters",
                             "control_semantics", "frozen_dynamics", "direct_parent_split_separation"]
        if runtime_probe is not None:
            from dsnnml.service.sac_runtime_preview import validate_sac_runtime

            try:
                validate_sac_runtime(result["parent_runtime"], runtime_probe())
                from dsnnml.service.sac_parent_authority import inspect_sac_parent_files

                refreshed = inspect_sac_parent_files(repository, jobs_root, job_id, read_guard=read_guard)
                if read_guard is not None:
                    from dsnnml.domain.artifacts import ArtifactRef

                    for raw in [*original["order"]["data_bindings"].values(), request["environment"]]:
                        local = ArtifactRef.from_value(raw).local_uri_path()
                        if local is not None:
                            read_guard(local)
                if (repository.get_run_with_order(job_id) != original
                        or refreshed["artifact_sha256"] != result["artifact_sha256"]
                        or refreshed["execution_fingerprint"] != result["execution_fingerprint"]):
                    raise ValueError("SAC parent changed during runtime observation")
            except (ValueError, TypeError, KeyError, OSError, EOFError):
                report["issues"] = [{"code": "SAC_CANDIDATE_RUNTIME_MISMATCH",
                    "description_zh": "当前节点启动环境与父模型不兼容或探测未完成；不会自动调整线程或启动训练。"}]
                return report
            report["checked"].append("sac_spawn_startup_runtime")
            report["pending_checks"].remove("sac_candidate_runtime_compatibility")
            report["pending_checks"].append("sac_execution_runtime_recheck")
        report["eligible"] = True
    except CandidateParentError as exc:
        report["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    except (KeyError, TypeError, ValueError, AttributeError, OSError, RecursionError, sqlite3.DatabaseError):
        report["issues"] = [{"code": "SAC_CANDIDATE_PREVIEW_FAILED",
                              "description_zh": "SAC父模型、新参数或新环境预检未通过；不会创建训练任务。"}]
    return report


def parent_report(repository, jobs_root, job_id, *, read_guard=None):
    """Return None for non-SAC authoritative orders; never select by user input."""
    report = {"schema_version": "1.0", "job_id": job_id, "check_scope": "sac_parent_numerical",
        "eligible": False, "submission_status": "not_available", "parent_eligibility": "not_fully_evaluated",
        "pending_checks": ["sac_candidate_runtime_compatibility", "new_dataset_compatibility",
                           "sac_candidate_order_admission", "onnx_execution", "training_and_quality",
                           "data_provenance_and_release_approval"], "observed_hashes": {}, "issues": []}
    try:
        record = repository.get_run_with_order(job_id)
        nodes = (record or {}).get("order", {}).get("recipe_snapshot", {}).get("nodes", [])
        if not any(isinstance(node, dict) and node.get("component") == "SACAgent" for node in nodes):
            return None
        result = sac_parent_preview(repository, jobs_root, job_id, read_guard=read_guard)
        report["observed_hashes"] = {**result["artifact_sha256"],
            "environment": result["environment_sha256"], "selected_content": result["selected_content_sha256"],
            "control_semantics": result["control_semantics_sha256"]}
        report["eligible"] = True
    except CandidateParentError as exc:
        report["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    except (KeyError, TypeError, ValueError, AttributeError, OSError, RecursionError, sqlite3.DatabaseError):
        report["issues"] = [{"code": "SAC_PARENT_PREVIEW_FAILED",
                              "description_zh": "父模型权威记录或数值预检不可用；本次不能提交候选。"}]
    return report
