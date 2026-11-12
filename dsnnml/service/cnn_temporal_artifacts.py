"""Bounded file-only inspection; never load tensors, scan references or delete."""

import hashlib
import json
import re
import stat
import threading
import time

from dsnnml.domain.cnn_temporal_retention import requires_cnn_temporal_retention
from dsnnml.service.checkpoint_integrity import (
    checkpoint_identity,
    inspect_checkpoint,
    read_manifest,
)

MAX_BYTES = 768 * 1024 * 1024
MAX_SECONDS = 10
_SLOT = threading.BoundedSemaphore(1)
_FILES = {"model.onnx": "onnx/blackbox_step.onnx", "model.pt": "cnn_temporal/model.pt",
          "report.json": "cnn_temporal/report.json", "card.json": "cnn_temporal/delivery_card.json"}


class BudgetExceeded(Exception):
    pass


def cnn_temporal_artifact_report(info, order, root, source_lookup=None):
    report = {"schema_version": "1.0", "job_id": info["job_id"], "status": "not_checked",
              "check_scope": "registered_delivery_and_recovery_files", "files": [], "issues": [],
              "cleanup_allowed": False, "references_checked": False, "source_files": [],
              "pending_checks": ["model_and_optimizer_payload", "feature_array_semantics",
                                 "root_card_and_events", "source_identity_and_payload", "dataset_artifacts",
                                 "resume_source_run_files",
                                 "reverse_references", "unknown_files", "actual_recovery"],
              "description_zh": "仅观察固定范围文件与凭据的一致性，不证明可恢复、可发布或可删除。"}
    def issue(code, message):
        report["issues"].append({"code": code, "description_zh": message})
        return report
    if info.get("status") != "succeeded":
        return issue("RUN_NOT_SUCCEEDED", "本预检仅检查成功Run；运行中、失败及取消不作完整交付判断。")
    if not requires_cnn_temporal_retention(order.get("recipe_snapshot")):
        return issue("UNSUPPORTED_RECIPE", "仅支持冻结CNN→LSTM组合的文件预检。")
    if not _SLOT.acquire(blocking=False):
        return issue("ARTIFACT_INSPECTION_BUSY", "已有制品预检，请稍后重试。")
    try:
        deadline, remaining = time.monotonic() + MAX_SECONDS, MAX_BYTES
        def consume(amount):
            nonlocal remaining
            remaining -= amount
            if remaining < 0 or time.monotonic() >= deadline:
                raise BudgetExceeded()
        def read(path, limit, *, metadata=False):
            consume(0)
            if path.resolve(strict=True) != path.absolute() or not stat.S_ISREG(path.stat().st_mode):
                raise ValueError("unsafe_path")
            size = path.stat().st_size
            if not 0 < size <= limit:
                raise ValueError("invalid_size")
            digest, chunks, count = hashlib.sha256(), [], 0
            with path.open("rb") as stream:
                while True:
                    amount = min(1024 * 1024, size - count + 1)
                    consume(amount)
                    chunk = stream.read(amount)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > size:
                        raise ValueError("file_changed")
                    digest.update(chunk)
                    if metadata:
                        chunks.append(chunk)
            if count != size:
                raise ValueError("file_changed")
            return (json.loads(b"".join(chunks)) if metadata else None,
                    {"size_bytes": count, "sha256": digest.hexdigest()})
        if root.name != info["job_id"] or root.resolve(strict=True) != root.absolute():
            raise ValueError("unsafe_run")
        receipt, _ = read(root / "cnn_temporal_publication.json", 64 * 1024, metadata=True)
        manifest, _ = read(root / "cnn_temporal_delivery.json", 64 * 1024, metadata=True)
        expected = set(_FILES.values()) | {"cnn_temporal/base_card.json"}
        if (not isinstance(receipt, dict) or set(receipt) != {"contract", "run_id", "model_identity", "files"}
                or receipt["contract"] != "cnn-temporal-publication-v1" or receipt["run_id"] != root.name
                or not isinstance(receipt["model_identity"], str) or not re.fullmatch("[0-9a-f]{64}", receipt["model_identity"])
                or not isinstance(receipt["files"], dict) or set(receipt["files"]) != expected):
            raise ValueError("invalid_publication_receipt")
        if (not isinstance(manifest, dict) or set(manifest) != {"contract", "run_id", "model_identity", "generation", "files"}
                or manifest["contract"] != "cnn-temporal-delivery-v1" or manifest["run_id"] != root.name
                or manifest["model_identity"] != receipt["model_identity"]
                or not isinstance(manifest["generation"], str)
                or not re.fullmatch(r"\.cnn-temporal-delivery-[a-z0-9_]+", manifest["generation"])
                or not isinstance(manifest["files"], dict) or set(manifest["files"]) != set(_FILES)):
            raise ValueError("invalid_delivery_manifest")
        targets = [(name, evidence) for name, evidence in receipt["files"].items()]
        for name, target in _FILES.items():
            if manifest["files"][name] != receipt["files"][target]:
                raise ValueError("internal_publication_evidence_mismatch")
            targets.append((manifest["generation"] + "/" + name, manifest["files"][name]))
        delivery_card = None
        for name, evidence in targets:
            limit = 2 * 1024 * 1024 if name.endswith(".json") else 128 * 1024 * 1024
            if (not isinstance(evidence, dict) or set(evidence) != {"size_bytes", "sha256"}
                    or type(evidence["size_bytes"]) is not int or not 0 < evidence["size_bytes"] <= limit
                    or not isinstance(evidence["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", evidence["sha256"])):
                raise ValueError("invalid_file_evidence")
            value, observed = read(root / name, evidence["size_bytes"], metadata=name == "cnn_temporal/delivery_card.json")
            if observed != evidence:
                raise ValueError("file_digest_mismatch")
            report["files"].append({"relative_path": name, "status": "files_verified", **observed})
            if name == "cnn_temporal/delivery_card.json":
                delivery_card = value
        checkpoint_root = root / "cnn_temporal_training"
        consume(2 * 64 * 1024)  # Two bounded manifest reads by the shared checker.
        stem, _ = checkpoint_identity("LSTMBlackbox", "cnn_temporal_lstm", "")
        checkpoint, status = read_manifest(checkpoint_root / (stem + "-resume.json"))
        if checkpoint is None:
            raise ValueError(status)
        fingerprint = checkpoint.get("execution_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
            raise ValueError("invalid_checkpoint_identity")
        if type(checkpoint.get("size_bytes")) is not int or not 0 < checkpoint["size_bytes"] <= 128 * 1024 * 1024:
            raise ValueError("invalid_checkpoint_size")
        path, checkpoint, status = inspect_checkpoint(checkpoint_root, "LSTMBlackbox", "cnn_temporal_lstm", fingerprint, consume=consume)
        if path is None:
            raise ValueError(status)
        report["files"].append({"relative_path": path.relative_to(root).as_posix(), "status": status,
                                "size_bytes": checkpoint["size_bytes"], "sha256": checkpoint["sha256"]})
        from dsnnml.service.cnn_temporal_links import inspect_temporal_links

        if delivery_card["model_identity"] != receipt["model_identity"]:
            raise ValueError("card_model_identity_mismatch")
        report["files"].extend(inspect_temporal_links(info, order, root, read, delivery_card))
        from dsnnml.service.cnn_temporal_source_files import inspect_source_files

        source_node = next(node for node in order["recipe_snapshot"]["nodes"] if node["component"] == "CNNFieldEncoder")
        report["source_files"] = inspect_source_files(source_node["parameters"]["source_job_id"], root, read, source_lookup)
        report["status"] = "files_verified"
    except BudgetExceeded:
        report["status"] = "incomplete"
        issue("INSPECTION_BUDGET_EXCEEDED", "达到读取量或时间上限；未完成的项目不能判定通过。")
    except FileNotFoundError:
        report["status"] = "invalid"
        issue("ARTIFACT_MISSING", "缺少提交凭据或其要求的制品。")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, RecursionError):
        report["status"] = "invalid"
        issue("ARTIFACT_INVALID", "凭据、路径、大小或摘要不一致，或文件无法安全读取。")
    finally:
        _SLOT.release()
    return report
