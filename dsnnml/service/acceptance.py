"""Versioned acceptance criteria, metric catalog, and result evaluation.

The module owns the complete acceptance-rule seam. Legacy v1 mappings remain
supported, while v2 uses explicit IDs, operators, scopes, units, and
required/optional semantics. Callers must not infer those rules themselves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence


class AcceptanceCriteriaError(ValueError):
    """The submitted acceptance criteria cannot be evaluated safely."""


@dataclass(frozen=True)
class MetricDefinition:
    operator: str
    unit: str
    paths: tuple[tuple[str, ...], ...]
    scopes: tuple[str, ...] = ("end_to_end",)
    output_metric: str = ""


@dataclass(frozen=True)
class NormalizedCriterion:
    criterion_id: str
    metric: str
    operator: str
    threshold: float
    unit: str
    scope: str
    required: bool
    paths: tuple[tuple[str, ...], ...]
    criteria_version: str


def _paths(metric: str, *extra: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    return (
        ("summary", metric),
        ("card", "evaluation", "summary", metric),
        ("card", "extra", metric),
        *(tuple(item) for item in extra),
    )


_METRICS = {
    "roc_auc": MetricDefinition("gte", "1", _paths("roc_auc")),
    "f1": MetricDefinition("gte", "1", _paths("f1")),
    "precision": MetricDefinition("gte", "1", _paths("precision")),
    "recall": MetricDefinition("gte", "1", _paths("recall")),
    "false_positive_rate": MetricDefinition("lte", "1", _paths("false_positive_rate")),
    "r2": MetricDefinition(
        "gte", "1", _paths("r2", ("card", "r2")), ("end_to_end", "output.*")
    ),
    "holdout_field_r2": MetricDefinition("gte", "1", _paths("holdout_field_r2")),
    "energy_captured": MetricDefinition("gte", "1", _paths("energy_captured")),
    "rmse": MetricDefinition(
        "lte", "metric_native", _paths("rmse"), ("output.*",)
    ),
    "mae": MetricDefinition(
        "lte", "metric_native", _paths("mae"), ("output.*",)
    ),
    "mse": MetricDefinition(
        "lte", "metric_native_squared", _paths("mse"), ("output.*",)
    ),
    "mape": MetricDefinition(
        "lte", "1", _paths("mape"), ("end_to_end", "output.*")
    ),
    "relative_l2": MetricDefinition("lte", "1", _paths("relative_l2")),
    "max_error": MetricDefinition(
        "lte", "metric_native", _paths("max_error"), ("output.*",)
    ),
    "max_abs_error": MetricDefinition(
        "lte",
        "metric_native",
        _paths(
            "max_abs_error",
            ("summary", "max_error"),
            ("card", "evaluation", "summary", "max_error"),
        ),
        ("output.*",),
        output_metric="max_error",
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
    "h2_relative_error": MetricDefinition("lte", "1", _paths("h2_relative_error")),
    "frequency_relative_error_max": MetricDefinition(
        "lte", "1", _paths("frequency_relative_error_max")
    ),
    "surrogate_p99_us": MetricDefinition("lte", "us", _paths("surrogate_p99_us")),
    "fmu_p99_us": MetricDefinition("lte", "us", _paths("fmu_p99_us")),
}

_NATIVE_UNITS = {"metric_native", "metric_native_squared"}


def supported_acceptance_metrics() -> tuple[str, ...]:
    """Return the stable metric names accepted by both contract versions."""

    return tuple(sorted(_METRICS))


def acceptance_metric_catalog() -> dict[str, Any]:
    """Return the versioned catalog used by forms and backend pre-validation."""

    metrics = []
    for name in supported_acceptance_metrics():
        definition = _METRICS[name]
        native = definition.unit in _NATIVE_UNITS
        metrics.append(
            {
                "metric": name,
                "operator": definition.operator,
                "unit_policy": (
                    "output_variable_squared"
                    if definition.unit == "metric_native_squared"
                    else "output_variable"
                    if native
                    else "fixed"
                ),
                "fixed_unit": "" if native else definition.unit,
                "supported_scopes": list(definition.scopes),
            }
        )
    return {
        "schema_version": "1.0",
        "criteria_versions": ["v1", "v2"],
        "scope_patterns": ["end_to_end", "output.<variable>"],
        "metrics": metrics,
    }


def variable_units_from_bindings(
    bindings: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Collect a conflict-free variable-unit catalog from ArtifactRefs."""

    units: dict[str, str] = {}
    for binding_name, raw_binding in (bindings or {}).items():
        if not isinstance(raw_binding, Mapping):
            continue
        metadata = raw_binding.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        raw_units = metadata.get("variable_units")
        if raw_units is None:
            continue
        if not isinstance(raw_units, Mapping):
            raise AcceptanceCriteriaError(
                f"data binding {binding_name} metadata.variable_units must be an object"
            )
        for raw_name, raw_unit in raw_units.items():
            if not isinstance(raw_name, str) or not isinstance(raw_unit, str):
                raise AcceptanceCriteriaError(
                    f"data binding {binding_name} variable units must map strings to strings"
                )
            name = raw_name.strip()
            unit = raw_unit.strip()
            if not name or not unit:
                raise AcceptanceCriteriaError(
                    f"data binding {binding_name} contains an empty variable unit"
                )
            previous = units.get(name)
            if previous is not None and previous != unit:
                raise AcceptanceCriteriaError(
                    f"conflicting units for output variable {name}: {previous} vs {unit}"
                )
            units[name] = unit
    return units


def normalize_acceptance_criteria(
    raw: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    variable_units: Mapping[str, str] | None = None,
) -> tuple[NormalizedCriterion, ...]:
    """Validate v1/v2 criteria and make every comparison choice explicit."""

    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        return _normalize_v1(raw)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise AcceptanceCriteriaError(
            "acceptance_criteria must be a v1 object or v2 array"
        )
    return _normalize_v2(raw, variable_units=variable_units or {})


def _normalize_v1(raw: Mapping[str, Any]) -> tuple[NormalizedCriterion, ...]:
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

        definition = _definition(metric_name, criterion_id)
        if explicit_operator is not None and explicit_operator != definition.operator:
            raise AcceptanceCriteriaError(
                f"acceptance metric {criterion_id} conflicts with its defined direction"
            )
        if metric_name in seen_metrics:
            raise AcceptanceCriteriaError(
                f"acceptance metric is specified more than once: {metric_name}"
            )
        threshold = _finite_threshold(raw_threshold, criterion_id)
        normalized.append(
            NormalizedCriterion(
                criterion_id=criterion_id,
                metric=metric_name,
                operator=definition.operator,
                threshold=threshold,
                unit=definition.unit,
                scope="end_to_end",
                required=True,
                paths=definition.paths,
                criteria_version="v1",
            )
        )
        seen_metrics.add(metric_name)
    return tuple(normalized)


def _normalize_v2(
    raw: Sequence[Mapping[str, Any]],
    *,
    variable_units: Mapping[str, str],
) -> tuple[NormalizedCriterion, ...]:
    if not raw:
        raise AcceptanceCriteriaError(
            "v2 acceptance_criteria must include a required end_to_end criterion"
        )
    normalized = []
    seen_ids = set()
    seen_targets = set()
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise AcceptanceCriteriaError(f"v2 criterion at index {index} must be an object")
        criterion_id = _required_text(item, "criterion_id", index)
        metric = _required_text(item, "metric", index)
        operator = _required_text(item, "operator", index)
        scope = _required_text(item, "scope", index)
        unit = _required_text(item, "unit", index)
        required = item.get("required", True)
        if not isinstance(required, bool):
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} required must be boolean"
            )
        if criterion_id in seen_ids:
            raise AcceptanceCriteriaError(f"duplicate criterion_id: {criterion_id}")

        definition = _definition(metric, metric)
        if operator not in {"gte", "lte"}:
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} operator must be gte or lte"
            )
        if operator != definition.operator:
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} conflicts with metric direction {definition.operator}"
            )
        output_name = _validate_scope(criterion_id, scope, definition)
        _validate_unit(
            criterion_id,
            unit,
            definition,
            output_name=output_name,
            variable_units=variable_units,
        )
        target = (metric, scope)
        if target in seen_targets:
            raise AcceptanceCriteriaError(
                f"acceptance metric and scope are specified more than once: {metric}@{scope}"
            )
        threshold = _finite_threshold(item.get("threshold"), criterion_id)
        normalized.append(
            NormalizedCriterion(
                criterion_id=criterion_id,
                metric=metric,
                operator=operator,
                threshold=threshold,
                unit=unit,
                scope=scope,
                required=required,
                paths=_scoped_paths(definition, output_name),
                criteria_version="v2",
            )
        )
        seen_ids.add(criterion_id)
        seen_targets.add(target)

    if not any(item.required and item.scope == "end_to_end" for item in normalized):
        raise AcceptanceCriteriaError(
            "v2 acceptance_criteria must include a required end_to_end criterion"
        )
    return tuple(normalized)


def evaluate_acceptance(
    raw: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    summary: Mapping[str, Any],
    card: Mapping[str, Any] | None = None,
    *,
    variable_units: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate required rules without changing the successful run status."""

    criteria = normalize_acceptance_criteria(raw, variable_units=variable_units)
    criteria_version = "v2" if _is_v2(raw) else "v1"
    schema_version = "2.0" if criteria_version == "v2" else "1.0"
    if not criteria:
        return {
            "schema_version": schema_version,
            "criteria_version": criteria_version,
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
    optional_warnings = []
    for criterion in criteria:
        actual = _resolve_metric(sources, criterion.paths)
        reason = None
        if actual is None:
            passed = False
            reason = "metric_unavailable"
            if criterion.required:
                missing.append(criterion.criterion_id)
        elif isinstance(actual, bool) or not isinstance(actual, Real):
            passed = False
            reason = "metric_not_numeric"
            if criterion.required:
                invalid.append(criterion.criterion_id)
            actual = None
        else:
            actual = float(actual)
            if not math.isfinite(actual):
                passed = False
                reason = "metric_not_finite"
                if criterion.required:
                    invalid.append(criterion.criterion_id)
                actual = None
            elif criterion.operator == "gte":
                passed = actual >= criterion.threshold
            else:
                passed = actual <= criterion.threshold
            if not passed and reason is None:
                reason = "threshold_not_met"
                if criterion.required:
                    failed.append(criterion.criterion_id)
        if not criterion.required and not passed:
            optional_warnings.append(criterion.criterion_id)

        item = {
            "criterion_id": criterion.criterion_id,
            "metric": criterion.metric,
            "operator": criterion.operator,
            "threshold": criterion.threshold,
            "actual": actual,
            "unit": criterion.unit,
            "scope": criterion.scope,
            "required": criterion.required,
            "passed": passed,
            "reason": reason,
        }
        if criteria_version == "v2":
            item["sample_count"] = _resolve_sample_count(sources)
            item["dataset_version"] = _resolve_dataset_version(sources)
        results.append(item)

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
        failed_metrics = [item.metric for item in criteria if item.criterion_id in failed]
        missing_metrics = [item.metric for item in criteria if item.criterion_id in missing]
        invalid_metrics = [item.metric for item in criteria if item.criterion_id in invalid]
        error = {
            "code": "ACCEPTANCE_FAILED",
            "message": message,
            "suggestion": "Inspect criterion results, then adjust data, parameters, or approved thresholds.",
            "retryable": False,
            "details": {
                "failed_metrics": failed_metrics,
                "missing_metrics": missing_metrics,
                "invalid_metrics": invalid_metrics,
                "failed_criteria": failed,
                "missing_criteria": missing,
                "invalid_criteria": invalid,
            },
        }
    result = {
        "schema_version": schema_version,
        "criteria_version": criteria_version,
        "status": status,
        "publishable": status == "passed",
        "required_count": sum(1 for item in criteria if item.required),
        "passed_count": sum(
            1
            for criterion, result_item in zip(criteria, results)
            if criterion.required and result_item["passed"]
        ),
        "criteria": results,
        "error": error,
    }
    if criteria_version == "v2":
        result["optional_warning_count"] = len(optional_warnings)
        result["optional_warning_criteria"] = optional_warnings
    return result


def _definition(metric: str, display_name: str) -> MetricDefinition:
    definition = _METRICS.get(metric)
    if definition is None:
        raise AcceptanceCriteriaError(f"unsupported acceptance metric: {display_name}")
    return definition


def _finite_threshold(raw: Any, criterion_id: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, Real):
        raise AcceptanceCriteriaError(
            f"acceptance threshold must be numeric: {criterion_id}"
        )
    threshold = float(raw)
    if not math.isfinite(threshold):
        raise AcceptanceCriteriaError(
            f"acceptance threshold must be finite: {criterion_id}"
        )
    return threshold


def _required_text(item: Mapping[str, Any], field: str, index: int) -> str:
    value = item.get(field)
    if not isinstance(value, str) or not value.strip():
        raise AcceptanceCriteriaError(
            f"v2 criterion at index {index} {field} must be a non-empty string"
        )
    return value.strip()


def _validate_scope(
    criterion_id: str,
    scope: str,
    definition: MetricDefinition,
) -> str:
    if scope == "end_to_end":
        if "end_to_end" not in definition.scopes:
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} does not support scope end_to_end"
            )
        return ""
    if scope.startswith("output."):
        output_name = scope[len("output.") :].strip()
        if not output_name or any(char.isspace() for char in output_name):
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} has an invalid output scope"
            )
        if "output.*" not in definition.scopes:
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} metric does not support output scope"
            )
        return output_name
    raise AcceptanceCriteriaError(
        f"v2 criterion {criterion_id} scope must be end_to_end or output.<variable>"
    )


def _validate_unit(
    criterion_id: str,
    unit: str,
    definition: MetricDefinition,
    *,
    output_name: str,
    variable_units: Mapping[str, str],
) -> None:
    if output_name and output_name not in variable_units:
        raise AcceptanceCriteriaError(
            f"v2 criterion {criterion_id} cannot verify output variable {output_name}"
        )
    if definition.unit not in _NATIVE_UNITS:
        if unit != definition.unit:
            raise AcceptanceCriteriaError(
                f"v2 criterion {criterion_id} unit must be {definition.unit}"
            )
        return
    if not output_name:
        raise AcceptanceCriteriaError(
            f"v2 criterion {criterion_id} requires output.<variable> scope for physical units"
        )
    expected = variable_units.get(output_name)
    if expected is None:
        raise AcceptanceCriteriaError(
            f"v2 criterion {criterion_id} cannot verify unit for output variable {output_name}"
        )
    if definition.unit == "metric_native_squared":
        expected = f"{expected}^2"
    if unit != expected:
        raise AcceptanceCriteriaError(
            f"v2 criterion {criterion_id} unit mismatch: expected {expected}, got {unit}"
        )


def _scoped_paths(
    definition: MetricDefinition,
    output_name: str,
) -> tuple[tuple[str, ...], ...]:
    if not output_name:
        return definition.paths
    metric = definition.output_metric or _metric_name_for_paths(definition)
    return (
        ("summary", "per_variable", output_name, metric),
        ("card", "evaluation", "per_variable", output_name, metric),
    )


def _metric_name_for_paths(definition: MetricDefinition) -> str:
    for path in definition.paths:
        if len(path) >= 2 and path[0] == "summary":
            return path[-1]
    raise RuntimeError("metric definition has no summary path")


def _is_v2(raw: Any) -> bool:
    return isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, Mapping))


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


def _resolve_sample_count(sources: Mapping[str, Any]) -> int | None:
    value = _resolve_metric(
        sources,
        (
            ("summary", "sample_count"),
            ("summary", "holdout_snapshots"),
            ("summary", "split", "holdout"),
            ("card", "evaluation", "sample_count"),
            ("card", "extra", "sample_count"),
        ),
    )
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _resolve_dataset_version(sources: Mapping[str, Any]) -> str | None:
    value = _resolve_metric(
        sources,
        (
            ("summary", "dataset_version"),
            ("card", "evaluation", "dataset_version"),
            ("card", "training", "dataset_version"),
            ("card", "extra", "dataset_version"),
        ),
    )
    if not isinstance(value, str) or not value.strip():
        return None
    return value
