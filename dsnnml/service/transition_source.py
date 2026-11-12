"""Bind dual-model transition to successful authoritative service deliveries."""

import copy

from dsnnml.service.benchmark_execution import read_benchmark_source
from dsnnml.service.sensitivity_source import _digest
from dsnnml.service.transition_worker import transition_isolated


def evaluate_transition_sources(manager, high, low, inputs, times, window, *, check_cancelled=None):
    """Inline samples remain declarations; neither training nor sessions mutate."""
    fixed = copy.deepcopy(dict(high=high, low=low, inputs=inputs, times=times, window=window))
    expected = {"job_id", "model_sha256", "input_names", "input_units", "output_names", "output_units"}
    for side in ("high", "low"):
        if not isinstance(fixed[side], dict) or set(fixed[side]) != expected:
            raise ValueError("transition requires exact service source references")

    def check():
        if check_cancelled is not None:
            check_cancelled()

    sources, raw, body = {}, {}, copy.deepcopy(fixed)
    for side in ("high", "low"):
        check()
        ref = fixed[side]
        raw[side], sources[side] = read_benchmark_source(manager, ref["job_id"], ref["model_sha256"])
        body[side].pop("job_id")
        body[side]["model_id"] = "transition-" + side
    check()
    numerical = transition_isolated(raw["high"], raw["low"], body, check_cancelled=check)
    for side in ("high", "low"):
        check()
        ref = fixed[side]
        _, refreshed = read_benchmark_source(manager, ref["job_id"], ref["model_sha256"])
        if refreshed != sources[side]:
            raise ValueError("transition source changed during evaluation")
    check()
    report = dict(contract="service-transition-evaluation-v1", sources=sources, report=numerical,
        input_request_sha256=_digest(fixed), model_execution_verified=True, dataset_binding_verified=False,
        physical_semantics_verified=False, training_performed=False, session_mutated=False,
        persisted=False, created_jobs=0, source_scope="authoritative_successful_run_current_delivery_bytes")
    report["report_sha256"] = _digest(report)
    return report
