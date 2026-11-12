"""Compose source pinning, isolated inference and source revalidation."""

from dsnnml.analysis.sensitivity_report import plan_sensitivity
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.sensitivity_source import _digest, read_sensitivity_source
from dsnnml.service.sensitivity_worker import analyze_isolated


def evaluate_source(manager, job_id, expected_sha256, analysis, selection, *, check_cancelled=None):
    plan_sensitivity(analysis)
    raw, source = read_sensitivity_source(manager, job_id, expected_sha256)
    report = analyze_isolated(raw, expected_sha256, analysis, selection, check_cancelled=check_cancelled)
    _, current = read_sensitivity_source(manager, job_id, expected_sha256)
    if current != source:
        raise CandidateParentError("SENSITIVITY_SOURCE_CHANGED", "分析期间来源Run或订单发生变化，拒绝交付报告。", 409)
    result = {"contract": "service-sensitivity-evaluation-v1", "source": source, "report": report,
              "persisted": False, "created_jobs": 0, "training_performed": False,
              "physical_semantics_verified": False}
    result["report_sha256"] = _digest(result)
    return result
