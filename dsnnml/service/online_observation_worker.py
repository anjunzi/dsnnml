"""Parent-side checks of an isolated online observation result."""

import hashlib
import json

from dsnnml.service.online_observation import DATA_LIMIT, MODEL_LIMIT, _identity, _read, _ref


def verify_report(body, report):
    if not isinstance(report, dict) or report.get("contract") != "online-supplied-observation-assessment-v1":
        raise ValueError("online worker report contract mismatch")
    flags = ("execution_authorized", "model_format_verified", "prediction_model_execution_verified",
             "label_truth_verified", "sample_novelty_verified", "scale_reference_verified", "runtime_hours_verified")
    if any(report.get(flag) is not False for flag in flags):
        raise ValueError("online report cannot authorize updates or claim unverified provenance")
    if report.get("source_binding_verified") is not True or report.get("binding_scope") != "local_bytes_and_declared_metadata_only":
        raise ValueError("online report binding scope mismatch")
    expected_status = "evaluated" if body.get("labels") is not None else "awaiting_labels"
    if report.get("status") != expected_status:
        raise ValueError("online report label availability mismatch")
    if report.get("policy") != body["policy"] or report.get("runtime_hours") != body["runtime_hours"]:
        raise ValueError("online report policy/runtime identity mismatch")
    sources = report.get("sources")
    roles = ["model", "observations"] + (["labels"] if body.get("labels") is not None else [])
    if not isinstance(sources, dict) or set(sources) != set(roles):
        raise ValueError("online report source count mismatch")
    for role in roles:
        ref = _ref(body[role], "model" if role == "model" else "dataset", "onnx" if role == "model" else "npz")
        if sources[role] != {**_identity(ref), "metadata": ref.metadata}:
            raise ValueError("online report source identity mismatch")
        _read(ref, MODEL_LIMIT if role == "model" else DATA_LIMIT)
    expected = dict(report)
    digest = expected.pop("assessment_identity_sha256", None)
    encoded = json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != digest:
        raise ValueError("online report digest mismatch")
    return report
