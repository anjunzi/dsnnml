"""Bounded labelled-window evidence, not a training or deployment command.

Inputs must already be aligned in sample order and physical coordinates. Source
identity/provenance is deliberately NOT certified by this numerical module.
"""

from dataclasses import asdict

import numpy as np

from dsnnml.training.online.incremental import IncrementalTrigger

MAX_ELEMENTS = 1_000_000


def _array(value, name):
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "fiu":
        raise ValueError(name + " must be a real numeric ndarray")
    if value.size > MAX_ELEMENTS:
        raise ValueError(name + " exceeds element budget")
    result = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(name + " must be finite")
    return result


def assess_online_window(predictions, targets, *, output_names, output_units,
                         error_scales, runtime_hours, config=None):
    """Return advisory evidence using abs(prediction-target)/declared scale.

    Names/units/scales follow output columns; scales are positive fixed physical
    magnitudes, NOT fitted from this window or divided by possibly-zero labels.
    The trigger uses maximum point error and maximum per-output mean error so
    adding healthy channels cannot dilute a faulty one. No trend/drift inferred
    from a single window. None targets means awaiting labels, never healthy.
    """
    trigger = IncrementalTrigger(config)
    trigger.decide(runtime_hours=runtime_hours)  # Validate even an unlabelled request.
    if not isinstance(predictions, np.ndarray) or predictions.ndim != 2:
        raise ValueError("predictions must have shape (samples, outputs)")
    n, width = predictions.shape
    if not 1 <= n <= 10000 or not 1 <= width <= 512:
        raise ValueError("window supports 1..10000 samples and 1..512 outputs")
    for name, values in (("output_names", output_names), ("output_units", output_units)):
        if not isinstance(values, (list, tuple)) or len(values) != width or any(
            not isinstance(v, str) or not v.strip() or v != v.strip() or len(v) > 128 for v in values
        ):
            raise ValueError(name + " must match output columns with nonempty bounded strings")
    if len(set(output_names)) != width:
        raise ValueError("output names must be unique")
    scales = _array(error_scales, "error_scales")
    if scales.shape != (width,) or not (scales > 0).all():
        raise ValueError("error_scales must contain one positive physical scale per output")
    prediction = _array(predictions, "predictions")
    policy = {name: value if type(value) is int else float(value) for name, value in asdict(trigger.config).items()}
    report = {"contract": "online-labelled-window-v1", "scope": "current_window_only",
        "sample_count": n, "policy": policy, "runtime_hours": float(runtime_hours),
        "coordinates": [{"name": name, "unit": unit, "error_scale": float(scale)}
                        for name, unit, scale in zip(output_names, output_units, scales)],
        "error_definition": "absolute_error_divided_by_declared_physical_scale",
        "channel_aggregation": "maximum_per_output_mean",
        "source_binding_verified": False, "execution_authorized": False,
        "trend_status": "not_evaluated", "input_drift_status": "not_evaluated"}
    if targets is None:
        report.update(status="awaiting_labels", recommended_action="none", metrics=None,
                      reason_zh="缺少真实标签，不能判断误差或据此建议训练；不代表模型正常。")
        return report
    if not isinstance(targets, np.ndarray) or targets.shape != prediction.shape:
        raise ValueError("targets must exactly match predictions; broadcasting is forbidden")
    if predictions.size + targets.size + scales.size > MAX_ELEMENTS:
        raise ValueError("combined observation window exceeds element budget")
    target = _array(targets, "targets")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        absolute = np.abs(prediction - target)
        errors = absolute / scales
    if not np.isfinite(errors).all() or not np.isfinite(absolute).all():
        raise ValueError("observation errors exceed finite numeric range")
    # Scale before reduction to avoid overflow in a mean of large finite values.
    maxima = errors.max(axis=0)
    safe = np.where(maxima > 0, maxima, 1.)
    means = (errors / safe).mean(axis=0) * maxima
    point_error, mean_error = float(maxima.max()), float(means.max())
    decision = trigger.decide(point_error=point_error, mean_error=mean_error,
                              n_new_samples=n, runtime_hours=runtime_hours)
    report.update(status="evaluated", recommended_action=decision.action, reason_zh=decision.reason,
        metrics={"point_error": point_error, "mean_error": mean_error,
                 "per_output": [{"name": name, "max_absolute_error": float(max_abs),
                                 "max_scaled_error": float(maximum), "mean_scaled_error": float(mean)}
                                for name, max_abs, maximum, mean in zip(output_names, absolute.max(axis=0), maxima, means)]})
    return report
