"""Bounded service-owned CNN lineage observations, never raw-data attestation."""

import re

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_parent_observation import _digest, _snapshot

MAX_DEPTH = 8
MAX_SOURCE_BYTES = 256 * 1024 * 1024


def _budget(manager, job_id, total):
    root = manager.order_path(job_id).parent
    try:
        total += sum(path.stat().st_size for path in (
            root / "order.json", root / "cnn/cnn_field.pt", root / "onnx/blackbox_step.onnx"))
    except OSError as exc:
        raise CandidateParentError("ONLINE_HISTORY_SOURCE_UNAVAILABLE", "父历史制品缺失或无法安全读取。", 409) from exc
    if total > MAX_SOURCE_BYTES:
        raise CandidateParentError("ONLINE_HISTORY_LIMIT", "父历史累计制品大小超过受控预算。", 409)
    return total


def inspect_history(manager, job_id, candidate, observation_meta, namespace):
    from dsnnml.service.online_candidate_review import _saved_order, declared_update_evidence

    entries, visited, total = [], set(), 0
    current, expected = job_id, None
    complete = True
    while current is not None:
        if not isinstance(current, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", current):
            raise CandidateParentError("ONLINE_HISTORY_INVALID", "父历史含无效任务标识。", 409)
        if current in visited:
            raise CandidateParentError("ONLINE_HISTORY_CYCLE", "父模型引用存在循环，不能认证历史完整。", 409)
        if len(entries) >= MAX_DEPTH:
            raise CandidateParentError("ONLINE_HISTORY_LIMIT", "父历史深度超过受控预算。", 409)
        visited.add(current)
        total = _budget(manager, current, total)
        snapshot = _snapshot(manager, current)
        if expected is not None and any(snapshot[key] != expected[key] for key in ("checkpoint_sha256", "model_sha256")):
            raise CandidateParentError("ONLINE_HISTORY_CHANGED", "祖先制品与子代固定引用不一致。", 409)
        order, node = _saved_order(manager, current)
        ref = order["data_bindings"][node["node_id"] + ".training_data"]
        evidence = declared_update_evidence(ref, node["parameters"], candidate, observation_meta, namespace)
        if evidence["parent_manifest_sha256"] is None:
            complete = False
        entry = {"snapshot": snapshot, "order_sha256": _digest(order),
            "manifest_sha256": evidence["parent_manifest_sha256"]}
        entries.append(entry)
        link = node["parameters"].get("incremental")
        if link is None:
            # An external initialization cannot establish its pre-import training history.
            if (order.get("initialization_policy", "runtime_policy") not in {"fresh", "runtime_policy"}
                    or "initialization_source" in order):
                complete = False
            current = None
        else:
            expected = link
            current = link["parent_job_id"]
    report = {"contract": "online-cnn-parent-history-v1", "complete_declared_history": complete,
        "scope": "service_orders_and_pinned_snapshots_with_declared_sample_ids",
        "raw_data_provenance_verified": False, "ancestor_dataset_bytes_reopened": False,
        "entries": entries, "source_bytes": total, "max_depth": MAX_DEPTH,
        "max_source_bytes": MAX_SOURCE_BYTES}
    verify_history(manager, report)
    return report


def verify_history(manager, report):
    from dsnnml.service.online_candidate_review import _saved_order

    try:
        if not 1 <= len(report["entries"]) <= MAX_DEPTH:
            raise CandidateParentError("ONLINE_HISTORY_LIMIT", "父历史深度超过受控预算。", 409)
        total = 0
        for entry in report["entries"]:
            job_id = entry["snapshot"]["job_id"]
            total = _budget(manager, job_id, total)
            if (_snapshot(manager, job_id) != entry["snapshot"]
                    or _digest(_saved_order(manager, job_id)[0]) != entry["order_sha256"]):
                raise CandidateParentError("ONLINE_HISTORY_CHANGED", "父历史在检查期间发生变化。", 409)
    except CandidateParentError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        raise CandidateParentError("ONLINE_HISTORY_CHANGED", "父历史在检查期间不可安全复核。", 409) from exc
