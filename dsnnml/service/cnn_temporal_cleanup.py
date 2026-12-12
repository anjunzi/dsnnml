"""Readonly retention observations, not a maintenance lease or execution plan."""

import sqlite3

from dsnnml.domain.cleanup_preview import cleanup_preview
from dsnnml.domain.cnn_temporal_retention import (
    cnn_temporal_retention_policy,
    requires_cnn_temporal_retention,
)
from dsnnml.service.cnn_temporal_artifacts import cnn_temporal_artifact_report
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.run_references import run_reference_report


def preview(job_id, root, db_path):
    info = {"job_id": job_id, "status": "unknown"}
    artifacts = {"job_id": job_id, "status": "not_checked", "issues": [], "pending_checks": ["artifact_observation"]}
    references = {"job_id": job_id, "status": "not_checked", "references": [], "issues": [],
                  "excluded_scopes": ["reference_observation"]}

    def blocked(code, description):
        report = cleanup_preview(info, artifacts, references)
        report["retention_plan"] = None
        report["blockers"].append({"code": code, "description_zh": description, "scopes": []})
        return report

    try:
        reader = ReadOnlyRunRepository(db_path)
        record = reader.get_run_with_order(job_id)
        if record is None or record["order"] is None:
            return blocked("AUTHORITY_UNAVAILABLE", "目标Run或订单缺少已提交记录，不能用缓存或本地文件补造。")
        info, order = record["run"], record["order"]
        if not requires_cnn_temporal_retention(order.get("recipe_snapshot")):
            return blocked("RETENTION_NOT_APPLICABLE", "当前保留计划仅适用于固定冻结CNN→LSTM合同。")
        from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

        graph = normalize_cnn_temporal_recipe(order["recipe_snapshot"])
        source_id = graph["nodes"][0]["parameters"]["source_job_id"]
        source = reader.get_run_with_order(source_id)
        references = run_reference_report(job_id, db_path)
        def lookup(identifier):
            current = reader.get_run_with_order(identifier)
            return (current["run"], current["order"]) if current else (None, None)
        artifacts = cnn_temporal_artifact_report(info, order, root, lookup)
        if (reader.get_run_with_order(job_id) != record or reader.get_run_with_order(source_id) != source):
            return blocked("OBSERVATION_CHANGED", "目标或来源的已提交记录在观察期间变化，本次不生成保留计划。")
        after = run_reference_report(job_id, db_path)
        if references != after:
            return blocked("OBSERVATION_CHANGED", "已提交引用观察在检查期间变化，请重新检查；不是隔离锁。")
        if artifacts["status"] == "files_verified":
            if cnn_temporal_artifact_report(info, order, root, lookup) != artifacts:
                return blocked("OBSERVATION_CHANGED", "交付文件观察发生变化，本次不生成保留计划。")
            if reader.get_run_with_order(job_id) != record or reader.get_run_with_order(source_id) != source:
                return blocked("OBSERVATION_CHANGED", "最终文件复核期间权威记录变化，本次不生成保留计划。")
            if run_reference_report(job_id, db_path) != references:
                return blocked("OBSERVATION_CHANGED", "最终文件复核期间已提交引用发生变化，本次不生成保留计划。")
        return cleanup_preview(info, artifacts, references, retention_policy=cnn_temporal_retention_policy())
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, RecursionError, sqlite3.Error):
        return blocked("AUTHORITY_UNAVAILABLE", "权威记录或检查内容无法安全读取；不修补记录、不触发训练或清理。")
