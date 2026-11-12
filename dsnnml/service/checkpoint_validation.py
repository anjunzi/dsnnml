"""Bounded, non-mutating inspection of a failed run's direct node checkpoints."""

import hashlib
import itertools
import re
import threading
import time

from dsnnml.service.checkpoint_integrity import inspect_checkpoint, read_manifest

_SLOT = threading.BoundedSemaphore(1)
MAX_BYTES = 256 * 1024 * 1024
MAX_ENTRIES = 128
MAX_SECONDS = 10
COMPONENTS = frozenset({"JointTemporalField", "LSTMBlackbox", "GNNTopologyModel", "FieldSurrogate",
                        "TransformerAnomalyDetector", "CNNFieldEncoder", "SACAgent", "ModalTruncationCompensator"})


class InspectionBudgetExceeded(Exception):
    pass


def checkpoint_validation_report(info, order, job_root):
    report = {"schema_version": "1.0", "job_id": info["job_id"],
              "check_scope": "direct_node_checkpoint_files", "status": "not_checked",
              "checkpoint_eligibility": "not_fully_evaluated", "nodes": [], "issues": [],
              "pending_checks": ["current_execution_fingerprint", "checkpoint_payload",
                                 "model_optimizer_rng_state", "data_artifacts", "actual_recovery"],
              "excluded_scopes": ["hpo_candidate_checkpoints", "completed_stage_reuse",
                                  "ancestor_checkpoints", "global_checkpoint_index"]}

    def issue(code, message):
        report["issues"].append({"code": code, "description_zh": message})
        return report

    if info.get("status") != "failed":
        return issue("JOB_NOT_RETRYABLE", "仅检查失败任务；此接口不改变任务状态。")
    if not _SLOT.acquire(blocking=False):
        return issue("CHECKPOINT_VALIDATION_BUSY", "检查点检查正在进行，请稍后重试。")
    try:
        deadline = time.monotonic() + MAX_SECONDS
        remaining = MAX_BYTES

        def consume(amount):
            nonlocal remaining
            remaining -= amount
            if remaining < 0 or time.monotonic() >= deadline:
                raise InspectionBudgetExceeded()

        if job_root.resolve(strict=True) != job_root.absolute():
            return issue("CHECKPOINT_SOURCE_UNAVAILABLE", "任务目录不可安全读取。")
        nodes = order["recipe_snapshot"]["nodes"]
        if not isinstance(nodes, list):
            raise ValueError("invalid nodes")
        if len(nodes) > MAX_ENTRIES:
            raise InspectionBudgetExceeded()
        stage_root = job_root / "stages"
        stages = {}
        if stage_root.exists():
            if stage_root.resolve(strict=True) != stage_root.absolute():
                return issue("CHECKPOINT_SOURCE_UNAVAILABLE", "阶段目录不可安全读取。")
            entries = list(itertools.islice(stage_root.iterdir(), MAX_ENTRIES + 1))
            if len(entries) > MAX_ENTRIES:
                raise InspectionBudgetExceeded()
            for path in entries:
                consume(0)
                if path.suffix != ".json":
                    continue
                stage, _ = read_manifest(path)
                if stage is None:
                    continue
                node_id, stage_id = stage.get("node_id"), stage.get("stage_id")
                if not isinstance(node_id, str) or not isinstance(stage_id, str):
                    continue
                name = hashlib.sha256(f"{stage_id}\0{node_id}".encode()).hexdigest()[:20]
                fingerprint = stage.get("execution_fingerprint")
                if (path.name != f"{name}.json" or not isinstance(fingerprint, str)
                        or not re.fullmatch("[0-9a-f]{64}", fingerprint)):
                    continue
                # Ambiguous histories must not arbitrarily select one identity.
                stages[node_id] = None if node_id in stages else stage
        for node in nodes:
            consume(0)
            component, node_id = node["component"], node["node_id"]
            if not isinstance(component, str) or not isinstance(node_id, str):
                raise ValueError("invalid node identity")
            if component not in COMPONENTS:
                continue
            if component == "SACAgent" and info.get("device", "cpu") != "cpu":
                continue
            result = {"node_id": node_id, "component": component,
                      "status": "not_checked", "reason": "stage_identity_unavailable",
                      "description_zh": "缺少唯一可核对的原阶段身份；尚未检查恢复文件。"}
            report["nodes"].append(result)
            if component == "CNNFieldEncoder" and "hpo" in node.get("parameters", {}):
                result.update(reason="hpo_candidates_excluded", description_zh="HPO 候选位于独立恢复路径，本接口不检查。")
                continue
            stage = stages.get(node_id)
            if stage is None or stage.get("component") != component:
                continue
            result.update(reason="file_check_not_completed", description_zh="文件检查尚未完成，请查看整体检查问题。")
            progress_root = job_root / "checkpoints" / ("field_candidate_in_progress"
                if component == "FieldSurrogate" and "incremental" in node.get("parameters", {}) else "in_progress")
            if component == "ModalTruncationCompensator":
                progress_root = job_root / "modal" / "in_progress"
            path, _manifest, reason = inspect_checkpoint(
                progress_root, component, node_id,
                stage["execution_fingerprint"], consume=consume,
            )
            result.update(reason=reason)
            if path is not None:
                result.update(status="files_verified", description_zh="文件大小、摘要及原阶段身份一致；未加载训练状态。")
            elif reason in {"source_missing", "manifest_not_found"}:
                result.update(status="not_found", description_zh="未找到直接节点检查点；不代表重试无法执行。")
            else:
                result.update(status="rejected", description_zh="检查点文件未通过完整性检查；未修改或删除原文件。")
        results = report["nodes"]
        report["status"] = "files_verified" if results and all(
            node["status"] == "files_verified" for node in results
        ) else "incomplete"
    except InspectionBudgetExceeded:
        report["status"] = "incomplete"
        issue("CHECKPOINT_VALIDATION_BUDGET", "检查达到文件数量、字节或时间预算，保留部分结果；未检查不等于损坏。")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        report["status"] = "incomplete"
        issue("CHECKPOINT_SOURCE_UNAVAILABLE", "原订单或任务文件不可安全读取，未执行任何恢复操作。")
    finally:
        _SLOT.release()
    return report
