"""Bind actual benchmark inference to authoritative current service delivery."""

import copy
import json
import re

from dsnnml.service.benchmark_worker import benchmark_isolated
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.sensitivity_source import _digest, read_sensitivity_source


def read_benchmark_source(manager, job_id, model_sha256):
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
        raise ValueError("invalid benchmark source identity")
    record = manager._orders.get_run_with_order(job_id)
    if record is None:
        raise ValueError("benchmark source not found")
    run, order = record["run"], record["order"]
    if (run.get("job_id") != job_id or run.get("status") != "succeeded"
            or not order.get("order_id") or run.get("order_id") != order["order_id"]
            or run.get("internal_execution_contract") or order.get("requested_delivery_format") != "onnx"):
        raise ValueError("benchmark requires successful owned ONNX delivery")
    raw, evidence = read_sensitivity_source(manager, job_id, model_sha256)
    from dsnnml.inference.storage_scope import require_independent_path

    guard = getattr(manager, "validate_storage_read", None) or require_independent_path
    order_path = manager.order_path(job_id)
    guard(order_path)
    disk_order = json.loads(_read_file(order_path, 8 * 1024 * 1024,
                                      missing_code="BENCHMARK_SOURCE_MISSING"))
    guard(order_path)
    if disk_order != order or manager._orders.get_run_with_order(job_id) != record:
        raise ValueError("benchmark source differs from authority")
    evidence.update(order_id=order["order_id"], authoritative_order_sha256=_digest(order),
                    authoritative_run_sha256=_digest(run))
    return raw, evidence


def evaluate_benchmark_source(manager, job_id, model_sha256, cases, *, check_cancelled=None):
    """Inline inputs remain declarations, not a verified dataset artifact."""
    if check_cancelled is not None:
        check_cancelled()
    fixed = copy.deepcopy(cases)
    raw, evidence = read_benchmark_source(manager, job_id, model_sha256)
    report = benchmark_isolated(raw, model_sha256, fixed, check_cancelled=check_cancelled)
    if check_cancelled is not None:
        check_cancelled()
    _, refreshed = read_benchmark_source(manager, job_id, model_sha256)
    if refreshed != evidence:
        raise ValueError("benchmark source changed during evaluation")
    if check_cancelled is not None:
        check_cancelled()
    result = {"contract": "service-benchmark-evaluation-v1", "source": evidence, "report": report,
              "input_request_sha256": _digest(fixed), "model_execution_verified": True,
              "dataset_binding_verified": False, "training_performed": False, "persisted": False,
              "created_jobs": 0, "source_scope": "authoritative_successful_run_current_delivery_bytes"}
    result["report_sha256"] = _digest(result)
    return result
