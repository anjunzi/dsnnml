"""Pin service-owned successful ONNX delivery without granting training rights."""

import hashlib
import json
import re

from dsnnml.inference.registry import MAX_MODEL_BYTES
from dsnnml.service.candidate_parent import CandidateParentError, _read_file


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_sensitivity_source(manager, job_id, expected_sha256):
    """Return immutable bytes plus evidence, never accept a caller-selected path.

    Model parsing/execution belongs in an isolated worker. A hash is a content
    pin, not proof of model accuracy or an authorization system.
    """
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise CandidateParentError("SENSITIVITY_SOURCE_INVALID", "需要明确的ONNX SHA256摘要。", 422)
    initial = manager.get(job_id)
    if initial is None:
        raise CandidateParentError("JOB_NOT_FOUND", "来源任务不存在。", 404)
    if initial.get("status") != "succeeded" or initial.get("job_id") != job_id:
        raise CandidateParentError("SENSITIVITY_SOURCE_NOT_READY", "来源必须是成功交付的对应Run。", 409)
    initial_digest = _digest(initial)
    try:
        from dsnnml.inference.storage_scope import require_independent_path

        guard = getattr(manager, "validate_storage_read", None) or require_independent_path

        def read(path, limit):
            guard(path)
            value = _read_file(path, limit, missing_code="SENSITIVITY_SOURCE_MISSING")
            guard(path)
            return value

        order_path = manager.order_path(job_id).absolute()
        model_path = manager.model_path(job_id).absolute()
        root = order_path.parent
        if root.name != job_id or model_path != root / "onnx" / "blackbox_step.onnx":
            raise ValueError("unexpected service delivery path")
        order_bytes = read(order_path, 8 * 1024 * 1024)
        order = json.loads(order_bytes)
        if not isinstance(order, dict) or not isinstance(order.get("recipe_snapshot"), dict):
            raise ValueError("missing service recipe snapshot")
        raw = read(model_path, MAX_MODEL_BYTES)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected_sha256:
            raise CandidateParentError("SENSITIVITY_MODEL_MISMATCH", "来源模型字节与固定摘要不一致。", 409)
        if (_digest(manager.get(job_id)) != initial_digest
                or read(order_path, 8 * 1024 * 1024) != order_bytes
                or hashlib.sha256(read(model_path, MAX_MODEL_BYTES)).hexdigest() != digest):
            raise CandidateParentError("SENSITIVITY_SOURCE_CHANGED", "读取期间来源Run或制品发生变化。", 409)
    except CandidateParentError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise CandidateParentError("SENSITIVITY_SOURCE_INVALID", "无法安全读取服务内模型来源。", 409) from exc
    return raw, {"job_id": job_id, "model_sha256": digest, "model_size_bytes": len(raw),
                 "run_state_sha256": initial_digest,
                 "order_snapshot_sha256": hashlib.sha256(order_bytes).hexdigest(),
                 "scope": "successful_service_run_current_delivery_bytes",
                 "model_contract_checked": False, "physical_semantics_verified": False}
