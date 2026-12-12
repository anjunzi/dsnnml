"""Bounded-worker adapter for existing package/source semantic revalidation.

Parent verifies source digests and the owned worker's evidence, not SVD/rollout.
This is not a recovery authorization or proof from an untrusted executor.
"""

import re

from dsnnml.service.pod_identification_contracts import reader_spec
from dsnnml.service.pod_projection_execution import _read, _reference


def _sources(body):
    groups = {}
    for role in ("artifact", "basis", "training", "evaluation"):
        values = body[role] if role in {"training", "evaluation"} else [body[role]]
        if not isinstance(values, list) or not 1 <= len(values) <= 128:
            raise ValueError("辨识状态重验来源数量无效。")
        groups[role] = []
        for value in values:
            model = role == "artifact"
            ref = _reference(value, "model" if model else "dataset", "zip" if model else "npz")
            limit = (16 * 1024 * 1024 if model else reader_spec(
                "pod-identification-basis-v1" if role == "basis" else "pod-identification-trajectory-v1")["byte_limit"])
            _read(ref, limit)
            groups[role].append({key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")})
    return groups


def inspect_state(body):
    from dsnnml.service.pod_identification_execution import verify_identification_from_artifacts

    ref = _reference(body["artifact"], "model", "zip")
    report = verify_identification_from_artifacts(_read(ref, 16 * 1024 * 1024),
        body["basis"], body["training"], body["evaluation"], expected_sha256=ref.checksum[7:],
        sample_period_seconds=body["sample_period_seconds"])
    return {**report, "source_identities": _sources(body), "sample_period_seconds": body["sample_period_seconds"]}


def verify_state_report(body, report):
    expected = {"contract": "pod-identification-state-verification-v1",
        "artifact_sha256": _reference(body["artifact"], "model", "zip").checksum[7:],
        "training_trajectory_count": len(body["training"]), "evaluation_trajectory_count": len(body["evaluation"]),
        "fit_state_verified": True, "evaluation_verified": True, "training_performed": False,
        "recovery_authorized": False, "physical_provenance_verified": False,
        "source_identities": _sources(body), "sample_period_seconds": body["sample_period_seconds"]}
    if not isinstance(report, dict) or set(report) != set(expected) | {"model_identity_sha256"}:
        raise ValueError("辨识状态证据字段无效。")
    for name, value in expected.items():
        if (report[name] != value or (type(value) in (bool, int) and type(report[name]) is not type(value))
                or (type(value) is float and type(report[name]) not in (int, float))):
            raise ValueError("辨识状态证据与固定来源不一致。")
    identity = report["model_identity_sha256"]
    if not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None:
        raise ValueError("辨识状态数值身份无效。")
    return report
