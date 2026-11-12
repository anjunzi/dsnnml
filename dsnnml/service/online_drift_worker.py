"""Check isolated evidence identity and consistency; no parent-side sorting."""

from dsnnml.service.online_drift import REPORT_CONTRACT, _digest, _source
from dsnnml.service.online_observation import _identity
from dsnnml.service.online_observation_contracts import DATA_LIMIT
from dsnnml.service.pod_projection_execution import _read


def verify_report(body, report):
    if not isinstance(report, dict) or report.get("contract") != REPORT_CONTRACT:
        raise ValueError("drift report contract mismatch")
    for flag in ("execution_authorized", "sample_provenance_verified", "physical_semantics_verified", "model_binding_verified"):
        if report.get(flag) is not False:
            raise ValueError("drift report cannot claim unverified authority")
    fixed = {"source_binding_verified": True, "binding_scope": "local_bytes_and_declared_metadata_only",
        "method": "maximum_absolute_empirical_cdf_difference", "scope": "per_feature_marginals_only",
        "threshold_comparison": "strictly_greater", "minimum_samples": body["minimum_samples"]}
    fixed.update({key: "not_evaluated" for key in (
        "model_error_status", "trend_status", "statistical_significance_status", "joint_distribution_status")})
    for key, value in fixed.items():
        if type(report.get(key)) is not type(value) or report[key] != value:
            raise ValueError("drift report policy or scope mismatch")
    sources = report.get("sources")
    if not isinstance(sources, dict) or set(sources) != {"reference", "current"}:
        raise ValueError("drift source roles mismatch")
    counts = []
    for role in ("reference", "current"):
        ref = _source(body[role])
        if sources[role] != {**_identity(ref), "metadata": ref.metadata}:
            raise ValueError("drift source identity mismatch")
        count = len(ref.metadata["sample_ids"])
        if type(report.get(role + "_sample_count")) is not int or report[role + "_sample_count"] != count:
            raise ValueError("drift sample count mismatch")
        counts.append(count)
        _read(ref, DATA_LIMIT)
    coordinates = [{**f, "threshold": float(t)} for f, t in zip(
        body["reference"]["metadata"]["features"], body["thresholds"])]
    if _digest(report.get("coordinates")) != _digest(coordinates):
        raise ValueError("drift coordinate policy mismatch")
    metrics = report.get("metrics")
    if min(counts) < body["minimum_samples"]:
        if metrics is not None or report.get("status") != "insufficient_samples":
            raise ValueError("drift insufficient evidence mismatch")
    else:
        if not isinstance(metrics, dict) or set(metrics) != {"maximum_distance", "per_feature"}:
            raise ValueError("drift metrics structure mismatch")
        features = metrics["per_feature"]
        if not isinstance(features, list) or len(features) != len(coordinates):
            raise ValueError("drift metric columns mismatch")
        for feature, coordinate in zip(features, coordinates):
            if not isinstance(feature, dict) or set(feature) != {"name", "distance", "exceeds_threshold"}:
                raise ValueError("drift feature metric structure mismatch")
            score = feature["distance"]
            if type(score) is not float or not 0 <= score <= 1 or feature["name"] != coordinate["name"]:
                raise ValueError("drift distance invalid")
            if feature["exceeds_threshold"] is not (score > coordinate["threshold"]):
                raise ValueError("drift threshold decision mismatch")
        maximum = max(f["distance"] for f in features)
        status = "threshold_exceeded" if any(f["exceeds_threshold"] for f in features) else "within_thresholds"
        if type(metrics["maximum_distance"]) is not float or metrics["maximum_distance"] != maximum or report.get("status") != status:
            raise ValueError("drift aggregate mismatch")
    expected = dict(report)
    digest = expected.pop("assessment_identity_sha256", None)
    if digest != _digest(expected):
        raise ValueError("drift report digest mismatch")
    return report
