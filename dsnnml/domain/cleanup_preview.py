"""Pure explanation of cleanup blockers; deliberately no executable plan."""


def cleanup_preview(info, artifacts, references, *, retention_policy=None):
    result = {"schema_version": "1.0", "job_id": info["job_id"], "status": "blocked",
              "cleanup_allowed": False, "execution_supported": False,
              "observations_atomic": False, "estimated_reclaimable_bytes": None,
              "checks": {}, "blockers": [],
              "description_zh": "只读清理阻断说明；不生成删除目标、计划凭据或执行授权。"}
    def block(code, description, scopes=None):
        result["blockers"].append({"code": code, "description_zh": description, "scopes": scopes or []})
    block("CLEANUP_EXECUTION_UNAVAILABLE", "尚未实现清理执行及隔离恢复，不允许删除。")
    block("OBSERVATIONS_NOT_ATOMIC", "文件检查与数据库引用扫描不是跨资源原子快照，未锁定后续提交/重试。")
    if info.get("status") != "succeeded":
        block("RUN_NOT_SUCCEEDED", "目标Run未成功，不能按成功制品清理。")
    if (not isinstance(artifacts, dict) or not isinstance(references, dict)
            or artifacts.get("job_id") != info["job_id"] or references.get("job_id") != info["job_id"]):
        block("INSPECTION_CONTEXT_MISMATCH", "检查结果缺失或不属于目标Run，不能合并。")
        return result
    result["checks"] = {
        "artifacts_status": artifacts.get("status", "not_checked"),
        "references_status": references.get("status", "not_checked"),
        "reference_declaration_count": len(references.get("references", [])),
        "artifact_issue_codes": [item["code"] for item in artifacts.get("issues", [])],
        "reference_issue_codes": [item["code"] for item in references.get("issues", [])],
    }
    if artifacts.get("status") != "files_verified":
        block("ARTIFACT_INSPECTION_NOT_VERIFIED", "制品检查未通过或未完成，请先处理对应检查问题。")
    if references.get("status") != "scanned":
        block("REFERENCE_SCAN_NOT_COMPLETE", "引用盘点未完成，部分结果不能解释为无引用。")
    if references.get("references"):
        block("REFERENCE_DECLARATIONS_FOUND", "发现引用或谱系声明；需分析实际保留义务，不能直接删除。")
    if references.get("indirect_references"):
        block("INDIRECT_REFERENCE_DECLARATIONS_FOUND", "已知记录图中发现间接引用或恢复祖先关系，仍须保留。")
    pending = artifacts.get("pending_checks", [])
    if pending:
        block("ARTIFACT_SEMANTICS_UNVERIFIED", "仍有模型、来源、特征或数据等未验证范围。", list(pending))
    excluded = references.get("excluded_scopes", [])
    if excluded:
        block("REFERENCE_COVERAGE_INCOMPLETE", "未覆盖在途、外部平台、文件内或其它引用，零命中不是删除许可。", list(excluded))
    if retention_policy is not None:
        # Roles are explanations from the existing retention contract, never
        # concrete move/delete paths or an executable manifest.
        owners = {row.get("owner_job_id"): row.get("owner_status", "not_observed")
                  for row in references.get("references", []) + references.get("indirect_references", [])
                  if row.get("owner_job_id") and row["owner_job_id"] != info["job_id"]}
        counts = {state: list(owners.values()).count(state) for state in sorted(set(owners.values()))}
        groups = [{"role": group["role"], "decision": "retain", "description_zh": group["description_zh"]}
                  for group in retention_policy["artifacts"] + retention_policy["external_dependencies"]]
        groups.append({"role": "unknown_files", "decision": "retain", "description_zh": "未知文件和未覆盖依赖默认保留；本计划不枚举删除目标。"})
        result["retention_plan"] = {"kind": "read_only_retention", "schema_version": "1.0",
            "isolation_supported": False, "groups": groups, "reference_status_counts": counts,
            "target_status": references.get("target_status", "not_observed"),
            "reference_scan_complete": references.get("status") == "scanned",
            "indirect_reference_count": len(references.get("indirect_references", [])),
            "unverified_scopes": sorted(set(pending + excluded)),
            "required_before_isolation": ["explicit_scope_approval", "durable_use_fence", "active_readers_drained",
                                          "final_reference_and_file_revalidation", "recoverable_journal_and_rollback"],
            "description_zh": "保留组说明不是已存在文件清单；状态来自已提交记录，不证明进程停止或下载结束。不形成移动/删除授权。"}
        if any(state in counts for state in ("running", "pending", "canceling", "reserved_without_run", "unknown", "not_observed")):
            block("ACTIVE_OR_UNRESOLVED_USERS", "存在运行、待执行、取消中、预留或状态不明的引用方；不能隔离。")
    return result
