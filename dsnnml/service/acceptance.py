"""Versioned acceptance criteria, metric catalog, and result evaluation.

The module owns the complete acceptance-rule seam. Only explicit v2 rule arrays
are supported. Callers must not infer IDs, directions, scopes, or units.
"""

from __future__ import annotations

import math
import typing as _typing
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence


class AcceptanceCriteriaError(ValueError):
    """The submitted acceptance criteria cannot be evaluated safely."""


@dataclass(frozen=True)
class MetricDefinition:
    operator: str
    unit: str
    paths: _typing.Tuple[_typing.Tuple[str, ...], ...]
    scopes: _typing.Tuple[str, ...] = ("end_to_end",)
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
    paths: _typing.Tuple[_typing.Tuple[str, ...], ...]
    criteria_version: str


def _paths(metric: str, *extra: Sequence[str]) -> _typing.Tuple[_typing.Tuple[str, ...], ...]:
    return (
        ("summary", metric),
        ("card", "evaluation", "summary", metric),
        ("card", "extra", metric),
        *(tuple(item) for item in extra),
    )


_METRICS = {
    "modal_recovered_energy_fraction": MetricDefinition(
        "gte", "1", (("summary", "evaluation", "recovered_energy_fraction"),
                     ("card", "evaluation", "recovered_energy_fraction")),
    ),
    "max_output_relative_l2": MetricDefinition("lte", "1", _paths("max_output_relative_l2")),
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


def supported_acceptance_metrics() -> _typing.Tuple[str, ...]:
    """Return the stable metric names accepted by the current contract."""

    return tuple(sorted(_METRICS))


def acceptance_metric_catalog() -> _typing.Dict[str, Any]:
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
                "requires_metric_validity": name in {"r2", "mape", "holdout_field_r2"},
                "description_zh": ("必须有同一评估报告的metric_validity证据；无效、缺失或仅诊断值不可验收。"
                                   if name in {"r2", "mape", "holdout_field_r2"}
                                   else "按既有作用域、单位及有限数值规则验收。"),
            }
        )
    return {
        "schema_version": "1.0",
        "criteria_versions": ["v2"],
        "scope_patterns": ["end_to_end", "output.<variable>"],
        "metrics": metrics,
    }


def variable_units_from_bindings(
    bindings: _typing.Union[Mapping[str, Any], None],
) -> _typing.Dict[str, str]:
    """Collect a conflict-free variable-unit catalog from ArtifactRefs."""

    units: _typing.Dict[str, str] = {}
    for binding_name, raw_binding in (bindings or {}).items():
        if not isinstance(raw_binding, Mapping):
            continue
        metadata = raw_binding.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        raw_units = metadata.get("variable_units")
        if metadata.get("contract_id") in {"pod-projection-trajectory-v1", "pod-identification-trajectory-v1"}:
            raw_units = {}
            for group in ("states", "outputs"):
                coordinates = metadata.get(group)
                if not isinstance(coordinates, list):
                    raise AcceptanceCriteriaError("POD轨迹须声明有序状态及输出单位。")
                for coordinate in coordinates:
                    if (not isinstance(coordinate, Mapping) or not isinstance(coordinate.get("name"), str)
                            or not isinstance(coordinate.get("unit"), str)):
                        raise AcceptanceCriteriaError("POD轨迹坐标须包含名称和单位。")
                    name = group + "/" + coordinate["name"]
                    if name in raw_units:
                        raise AcceptanceCriteriaError("POD轨迹坐标不能重名。")
                    raw_units[name] = coordinate["unit"]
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
    raw: Sequence[Mapping[str, Any]],
    *,
    variable_units: _typing.Union[Mapping[str, str], None] = None,
) -> _typing.Tuple[NormalizedCriterion, ...]:
    """Validate the sole rule-array contract; an empty array requests no acceptance."""

    if not isinstance(raw, list):
        raise AcceptanceCriteriaError("acceptance_criteria must be a v2 array")
    if not raw:
        return ()
    return _normalize_v2(raw, variable_units=variable_units or {})


def _normalize_v2(
    raw: Sequence[Mapping[str, Any]],
    *,
    variable_units: Mapping[str, str],
) -> _typing.Tuple[NormalizedCriterion, ...]:
    normalized = []
    seen_ids = set()
    seen_targets = set()
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise AcceptanceCriteriaError(f"v2 criterion at index {index} must be an object")
        unknown = set(item) - {"criterion_id", "metric", "operator", "threshold", "scope", "unit", "required"}
        if unknown:
            raise AcceptanceCriteriaError(f"unknown criterion fields at index {index}: {sorted(unknown)}")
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
    raw: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    card: _typing.Union[Mapping[str, Any], None] = None,
    *,
    variable_units: _typing.Union[Mapping[str, str], None] = None,
) -> _typing.Dict[str, Any]:
    """Evaluate required rules without changing the successful run status."""

    criteria = normalize_acceptance_criteria(raw, variable_units=variable_units)
    criteria_version = "v2"
    schema_version = "2.0"
    if not criteria:
        return {
            "schema_version": schema_version,
            "criteria_version": criteria_version,
            "status": "not_requested",
            "publishable": False,
            "required_count": 0,
            "passed_count": 0,
            "criteria": [],
            "optional_warning_count": 0,
            "optional_warning_criteria": [],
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
        if criterion.metric in {"r2", "mape", "holdout_field_r2"}:
            from dsnnml.training.metric_validity import qualified_metric

            evaluation = (card or {}).get("evaluation")
            if evaluation is None:
                evaluation = summary.get("evaluation", summary)
            output = criterion.scope[len("output."):] if criterion.scope.startswith("output.") else None
            actual, reason = qualified_metric(evaluation, "r2" if criterion.metric == "holdout_field_r2" else criterion.metric, output)
        if reason is not None:
            passed = False
            if criterion.required:
                invalid.append(criterion.criterion_id)
            # Retain finite diagnostic values but never stringify invalid objects.
            if type(actual) not in (int, float) or not math.isfinite(actual):
                actual = None
        elif actual is None:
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
) -> _typing.Tuple[_typing.Tuple[str, ...], ...]:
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


def _resolve_sample_count(sources: Mapping[str, Any]) -> _typing.Union[int, None]:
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


def _resolve_dataset_version(sources: Mapping[str, Any]) -> _typing.Union[str, None]:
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
