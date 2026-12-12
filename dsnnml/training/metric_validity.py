"""Data-derived regression eligibility, separate from finite diagnostic numbers."""
import json
import math
from copy import deepcopy

CONTRACT = "regression-metric-validity-v1"


def variable_evidence(sample_count, zero_target_count, target_constant, target_variation_positive):
    if (type(sample_count) is not int or sample_count < 1
            or type(zero_target_count) is not int or not 0 <= zero_target_count <= sample_count
            or type(target_constant) is not bool or type(target_variation_positive) is not bool
            or sample_count == 1 and not target_constant
            or zero_target_count == sample_count and not target_constant
            or target_constant and zero_target_count not in (0, sample_count)):
        raise ValueError("invalid regression target evidence")
    r2_reason = ("insufficient_samples" if sample_count < 2 else "constant_target" if target_constant
                 else "target_variation_unresolved" if not target_variation_positive else None)
    def status(reason):
        return {"valid": reason is None, "reason": reason}
    return {"sample_count": sample_count, "zero_target_count": zero_target_count,
            "target_constant": target_constant, "target_variation_positive": target_variation_positive,
            "metrics": {"r2": status(r2_reason), "mape": status("zero_targets" if zero_target_count else None),
                        **{name: status(None) for name in ("rmse", "mae", "max_error")}}}


def build_validity(per_variable):
    summary = {}
    for metric in ("r2", "mape"):
        invalid = sorted(name for name, evidence in per_variable.items() if not evidence["metrics"][metric]["valid"])
        summary[metric] = {"valid": bool(per_variable) and not invalid,
            "reason": "missing_evidence" if not per_variable else "invalid_constituent" if invalid else None,
            "invalid_variables": invalid}
    return {"contract": CONTRACT, "per_variable": deepcopy(per_variable), "summary": summary}


def qualified_metric(evaluation, metric, output_name=None):
    """Return (value, rejection reason); never resolve a value outside its report.

    Evidence is service-generated report metadata, not authentication of arbitrary
    user-supplied files. Existing Run/source integrity checks remain mandatory.
    """
    if not isinstance(evaluation, dict):
        return None, "metric_validity_missing"
    validity = evaluation.get("metric_validity")
    if not isinstance(validity, dict) or validity.get("contract") != CONTRACT:
        return None, "metric_validity_missing"
    try:
        variables = validity["per_variable"]
        values = evaluation["per_variable"]
        if (not isinstance(variables, dict) or not variables or not isinstance(values, dict)
                or set(variables) != set(values)
                or any(not isinstance(name, str) or not name.strip() for name in variables)):
            raise ValueError("mismatched variables")
        canonical = {}
        for name, evidence in variables.items():
            canonical[name] = variable_evidence(*(evidence[key] for key in (
                "sample_count", "zero_target_count", "target_constant", "target_variation_positive")))
        # JSON distinguishes bool from int; Python dict equality alone does not.
        if json.dumps(validity, sort_keys=True, allow_nan=False) != json.dumps(build_validity(canonical), sort_keys=True, allow_nan=False):
            raise ValueError("inconsistent validity")
        if output_name is not None:
            value = values[output_name][metric]
            status = canonical[output_name]["metrics"][metric]
        else:
            value = evaluation["summary"][metric]
            status = validity["summary"][metric]
        if not status["valid"]:
            return value, "metric_" + status["reason"]
        selected = [values[output_name][metric]] if output_name is not None else [v[metric] for v in values.values()]
        if any(type(v) not in (int, float) for v in [value, *selected]):
            return None, "metric_not_numeric"
        if any(not math.isfinite(v) for v in [value, *selected]):
            return None, "metric_not_finite"
        if output_name is None and not math.isclose(value, sum(v / len(selected) for v in selected), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("macro value inconsistent with outputs")
        return value, None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "metric_validity_invalid"
