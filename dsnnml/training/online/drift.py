"""Bounded marginal ECDF distances; no significance test or training decision."""

import numpy as np

MAX_ELEMENTS = 1_000_000


def _matrix(value, name):
    if (not isinstance(value, np.ndarray) or value.ndim != 2
            or value.dtype.kind not in "fiu" or value.dtype.itemsize > 8):
        raise ValueError(name + " must be a real numeric matrix of at most 64-bit precision")
    if not 1 <= value.shape[0] <= 10000 or not 1 <= value.shape[1] <= 512:
        raise ValueError(name + " supports 1..10000 rows and 1..512 features")
    if value.size > MAX_ELEMENTS:
        raise ValueError("drift element budget exceeded")
    # ECDF ordering must not silently collapse distinct integer observations.
    if value.dtype.kind in "iu" and (np.any(value > 2**53) or np.any(value < -(2**53))):
        raise ValueError(name + " integers exceed exact float64 range")
    result = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(name + " must be finite")
    return result


def assess_input_drift(reference, current, *, feature_names, feature_units,
                       thresholds, minimum_samples):
    """Compare aligned physical columns, allowing unequal window row counts.

    Score is max |F_reference(x)-F_current(x)|, including tied observations.
    Threshold exceedance is strictly greater, not greater-or-equal. Thresholds
    are caller policy, not calibrated p-values. Marginals miss changes solely
    in cross-feature dependence; temporal order and model error are not tested.
    """
    if type(minimum_samples) is not int or not 1 <= minimum_samples <= 10000:
        raise ValueError("minimum_samples must be an integer in 1..10000")
    left, right = _matrix(reference, "reference"), _matrix(current, "current")
    width = left.shape[1]
    if right.shape[1] != width:
        raise ValueError("window feature counts must match")
    if left.size + right.size + width > MAX_ELEMENTS:
        raise ValueError("combined drift element budget exceeded")
    for key, values in (("feature_names", feature_names), ("feature_units", feature_units)):
        if (not isinstance(values, (list, tuple)) or len(values) != width or any(
                not isinstance(v, str) or not v.strip() or v != v.strip() or len(v) > 128
                for v in values)):
            raise ValueError(key + " must match columns with bounded nonempty strings")
    if len(set(feature_names)) != width:
        raise ValueError("feature_names must be unique")
    if (not isinstance(thresholds, (list, tuple)) or len(thresholds) != width or any(
            type(v) not in (int, float) or not 0 <= v <= 1
            for v in thresholds)):
        raise ValueError("thresholds must contain one finite number in [0,1] per feature")
    report = {
        "contract": "online-marginal-input-drift-v1",
        "method": "maximum_absolute_empirical_cdf_difference",
        "scope": "per_feature_marginals_only",
        "reference_sample_count": len(left), "current_sample_count": len(right),
        "minimum_samples": minimum_samples, "threshold_comparison": "strictly_greater",
        "coordinates": [{"name": n, "unit": u, "threshold": float(t)}
                        for n, u, t in zip(feature_names, feature_units, thresholds)],
        "source_binding_verified": False, "execution_authorized": False,
        "model_error_status": "not_evaluated", "trend_status": "not_evaluated",
        "statistical_significance_status": "not_evaluated",
        "joint_distribution_status": "not_evaluated",
        "metrics": None,
    }
    if min(len(left), len(right)) < minimum_samples:
        report.update(status="insufficient_samples", reason_zh="窗口样本不足，不判定正常或漂移。")
        return report
    features = []
    for i, (name, threshold) in enumerate(zip(feature_names, thresholds)):
        a, b = np.sort(left[:, i]), np.sort(right[:, i])
        points = np.union1d(a, b)
        score = float(np.max(np.abs(
            np.searchsorted(a, points, side="right") / len(a)
            - np.searchsorted(b, points, side="right") / len(b))))
        features.append({"name": name, "distance": score, "exceeds_threshold": score > threshold})
    exceeded = any(f["exceeds_threshold"] for f in features)
    report.update(
        status="threshold_exceeded" if exceeded else "within_thresholds",
        reason_zh="分布距离超过配置阈值；不等于模型误差上升。" if exceeded
        else "各特征分布距离未超过配置阈值；不证明模型正常或联合分布不变。",
        metrics={"maximum_distance": max(f["distance"] for f in features), "per_feature": features})
    return report
