"""Versioned v1 acceptance-criteria validation and result evaluation.

The public production-order contract currently carries a mapping from metric
name to threshold.  This module is the only place allowed to infer comparison
direction for that legacy shape.  Unknown names are rejected instead of being
guessed, and execution success remains independent from acceptance success.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence


class AcceptanceCriteriaError(ValueError):
    """The submitted legacy acceptance criteria cannot be evaluated safely."""


@dataclass(frozen=True)
class MetricDefinition:
    operator: str
    unit: str
    paths: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class NormalizedCriterion:
    criterion_id: str
    metric: str
    operator: str
    threshold: float
    unit: str
    paths: tuple[tuple[str, ...], ...]


def _paths(metric: str, *extra: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    return (
        ("summary", metric),
        ("card", "evaluation", "summary", metric),
        ("card", "extra", metric),
        *(tuple(item) for item in extra),
    )


_METRICS = {
    "r2": MetricDefinition("gte", "1", _paths("r2", ("card", "r2"))),
    "holdout_field_r2": MetricDefinition(
        "gte",
        "1",
        _paths("holdout_field_r2"),
    ),
    "energy_captured": MetricDefinition("gte", "1", _paths("energy_captured")),
    "rmse": MetricDefinition("lte", "metric_native", _paths("rmse")),
    "mae": MetricDefinition("lte", "metric_native", _paths("mae")),
    "mse": MetricDefinition("lte", "metric_native_squared", _paths("mse")),
    "mape": MetricDefinition("lte", "1", _paths("mape")),
    "relative_l2": MetricDefinition("lte", "1", _paths("relative_l2")),
    "max_error": MetricDefinition("lte", "metric_native", _paths("max_error")),
    "max_abs_error": MetricDefinition(
        "lte",
        "metric_native",
        _paths(
            "max_abs_error",
            ("summary", "max_error"),
            ("card", "evaluation", "summary", "max_error"),
        ),
    ),
    "mass_residual": MetricDefinition(
        "lte",
        "1",
        _paths(
            "mass_residual",
            ("summary", "conservation_residual", "mass_residual"),
            ("card", "physics", "conservation_residual", "mass_residual"),
        ),
    ),
    "momentum_residual": MetricDefinition(
        "lte",
        "1",
        _paths(
            "momentum_residual",
            ("summary", "conservation_residual", "momentum_residual"),
            ("card", "physics", "conservation_residual", "momentum_residual"),
        ),
    ),
    "h2_relative_error": MetricDefinition(
        "lte",
        "1",
        _paths("h2_relative_error"),
    ),
    "frequency_relative_error_max": MetricDefinition(
        "lte",
        "1",
        _paths("frequency_relative_error_max"),
    ),
    "surrogate_p99_us": MetricDefinition(
        "lte",
        "us",
        _paths("surrogate_p99_us"),
    ),
    "fmu_p99_us": MetricDefinition("lte", "us", _paths("fmu_p99_us")),
}


def supported_acceptance_metrics() -> tuple[str, ...]:
    """Return the stable metric names accepted by the v1 contract."""

    return tuple(sorted(_METRICS))


def normalize_acceptance_criteria(
    raw: Mapping[str, Any] | None,
) -> tuple[NormalizedCriterion, ...]:
    """Validate a v1 mapping and make every inferred choice explicit."""

    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise AcceptanceCriteriaError("acceptance_criteria must be an object")

    normalized = []
    seen_metrics = set()
    for criterion_id, raw_threshold in raw.items():
        if not isinstance(criterion_id, str) or not criterion_id.strip():
            raise AcceptanceCriteriaError(
                "acceptance_criteria metric names must be non-empty strings"
            )
        metric_name = criterion_id.strip()
        explicit_operator = None
        if metric_name.endswith("_min"):
            metric_name = metric_name[:-4]
            explicit_operator = "gte"
        elif metric_name.endswith("_max"):
            metric_name = metric_name[:-4]
            explicit_operator = "lte"

        definition = _METRICS.get(metric_name)
        if definition is None:
            raise AcceptanceCriteriaError(
                f"unsupported acceptance metric: {criterion_id}"
            )
        if explicit_operator is not None and explicit_operator != definition.operator:
            raise AcceptanceCriteriaError(
                f"acceptance metric {criterion_id} conflicts with its defined direction"
            )
        if metric_name in seen_metrics:
            raise AcceptanceCriteriaError(
                f"acceptance metric is specified more than once: {metric_name}"
            )
        if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, Real):
            raise AcceptanceCriteriaError(
                f"acceptance threshold must be numeric: {criterion_id}"
            )
        threshold = float(raw_threshold)
        if not math.isfinite(threshold):
            raise AcceptanceCriteriaError(
                f"acceptance threshold must be finite: {criterion_id}"
            )

        normalized.append(
            NormalizedCriterion(
                criterion_id=criterion_id,
                metric=metric_name,
                operator=definition.operator,
                threshold=threshold,
                unit=definition.unit,
                paths=definition.paths,
            )
        )
        seen_metrics.add(metric_name)
    return tuple(normalized)


def evaluate_acceptance(
    raw: Mapping[str, Any] | None,
    summary: Mapping[str, Any],
    card: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate required end-to-end v1 criteria without changing run status."""

    criteria = normalize_acceptance_criteria(raw)
    if not criteria:
        return {
            "schema_version": "1.0",
            "criteria_version": "v1",
            "status": "not_requested",
            "publishable": False,
            "required_count": 0,
            "passed_count": 0,
            "criteria": [],
            "error": None,
        }

    sources = {"summary": summary, "card": card or {}}
    results = []
    missing = []
    invalid = []
    failed = []
    for criterion in criteria:
        actual = _resolve_metric(sources, criterion.paths)
        reason = None
        if actual is None:
            passed = False
            reason = "metric_unavailable"
            missing.append(criterion.metric)
        elif isinstance(actual, bool) or not isinstance(actual, Real):
            passed = False
            reason = "metric_not_numeric"
            invalid.append(criterion.metric)
            actual = None
        else:
            actual = float(actual)
            if not math.isfinite(actual):
                passed = False
                reason = "metric_not_finite"
                invalid.append(criterion.metric)
                actual = None
            elif criterion.operator == "gte":
                passed = actual >= criterion.threshold
            else:
                passed = actual <= criterion.threshold
            if not passed and reason is None:
                reason = "threshold_not_met"
                failed.append(criterion.metric)

        results.append(
            {
                "criterion_id": criterion.criterion_id,
                "metric": criterion.metric,
                "operator": criterion.operator,
                "threshold": criterion.threshold,
                "actual": actual,
                "unit": criterion.unit,
                "scope": "end_to_end",
                "required": True,
                "passed": passed,
                "reason": reason,
            }
        )

    if missing or invalid:
        status = "error"
        message = "required acceptance metrics were unavailable or invalid"
    elif failed:
        status = "failed"
        message = "one or more required acceptance criteria were not met"
    else:
        status = "passed"
        message = ""

    error = None
    if status != "passed":
        error = {
            "code": "ACCEPTANCE_FAILED",
            "message": message,
            "suggestion": "Inspect criterion results, then adjust data, parameters, or approved thresholds.",
            "retryable": False,
            "details": {
                "failed_metrics": failed,
                "missing_metrics": missing,
                "invalid_metrics": invalid,
            },
        }
    return {
        "schema_version": "1.0",
        "criteria_version": "v1",
        "status": status,
        "publishable": status == "passed",
        "required_count": len(criteria),
        "passed_count": sum(1 for item in results if item["passed"]),
        "criteria": results,
        "error": error,
    }


def _resolve_metric(
    sources: Mapping[str, Any],
    paths: Sequence[Sequence[str]],
) -> Any:
    for path in paths:
        current: Any = sources
        found = True
        for segment in path:
            if not isinstance(current, Mapping) or segment not in current:
                found = False
                break
            current = current[segment]
        if found and current is not None:
            return current
    return None
