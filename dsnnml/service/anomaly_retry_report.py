"""Read-only public diagnostics while Transformer search admission is gated."""

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD, _validate


def retry_report(repository, job_id):
    source = repository.get_run_with_order(job_id)
    if source is None:
        return None
    nodes = source["order"].get("recipe_snapshot", {}).get("nodes", [])
    if (len(nodes) != 1 or nodes[0].get("component") != "TransformerAnomalyDetector"
            or "hpo" not in nodes[0].get("parameters", {})):
        return None
    report = dict(schema_version="1.0", job_id=job_id, check_scope="retry_admission", eligible=False,
        checkpoint_eligibility="not_evaluated", idempotent_replay=False, existing_job_id=None,
        resolved_device=None, checked=[], pending_checks=["public_search_admission", "source_authority",
            "owned_tree_exit", "checkpoint_integrity", "numerical_restore", "execution_recheck", "actual_recovery"],
        issues=[])
    def issue(code, message):
        report["issues"].append(dict(code=code, description_zh=message))
    run = source["run"]
    if run.get("status") != "failed":
        issue("JOB_NOT_RETRYABLE", "仅失败来源可检查搜索恢复；取消、成功或运行中任务不可直接续训。")
    else:
        report["checked"].append("failed_source_status")
    root_id = run.get("root_job_id")
    root = repository.get_run_with_order(root_id) if isinstance(root_id, str) else None
    if root is None or root["order"] != source["order"]:
        issue("TRANSFORMER_SEARCH_ROOT_UNAVAILABLE", "搜索根任务记录缺失或订单不一致，需先核对任务状态。")
    else:
        report["checked"].append("root_order_observation")
        if root["run"].get(EXECUTION_FIELD) is not None:
            issue("TRANSFORMER_SEARCH_EXECUTION_RESERVED", "搜索根任务仍有执行占用；不得仅按任务终态或经过时间清除。")
        ledger = root["run"].get(FIELD)
        if ledger is not None:
            try:
                _validate(ledger, nodes[0]["parameters"]["hpo"]["timeout_seconds"])
            except (KeyError, TypeError, ValueError):
                issue("TRANSFORMER_SEARCH_BUDGET_INVALID", "搜索预算记录无法校验，不能据此允许恢复。")
            else:
                report["checked"].append("persisted_budget_observation")
                if ledger["active"] is not None:
                    issue("TRANSFORMER_SEARCH_PREVIEW_RESERVED", "已有数值预检占用，等待其完成或证明所属执行已停止。")
                if ledger["charged_seconds"] >= ledger["total_seconds"]:
                    issue("TRANSFORMER_SEARCH_BUDGET_EXHAUSTED", "搜索累计时间预算已用尽，不能继续本次搜索。")
    report["pending_checks"][0] = "paid_submission_numerical_preview"
    issue("TRANSFORMER_SEARCH_SUBMISSION_RECHECK_REQUIRED",
          "公开搜索重试提交时将执行计入累计时间预算的隔离数值预检；本只读报告未验证checkpoint，eligible=false不等于已确定不可恢复。")
    if (repository.get_run_with_order(job_id) != source
            or (root is not None and repository.get_run_with_order(root_id) != root)):
        report["checked"] = []
        report["issues"] = []
        issue("TRANSFORMER_SEARCH_OBSERVATION_CHANGED", "检查期间任务状态发生变化，请重新检查；本次未进行任何预留或扣费。")
    return report
