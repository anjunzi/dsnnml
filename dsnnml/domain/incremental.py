"""Immutable parent identity for controlled native candidate training."""

import re


def validate_incremental(spec, parameters=None, component="CNNFieldEncoder"):
    required = {"parent_job_id", "checkpoint_sha256", "model_sha256", "reason"}
    if not isinstance(spec, dict) or not required <= set(spec) or set(spec) - required - {"assessment", "update_policy", "transfer", "ewc"}:
        raise ValueError("incremental requires parent_job_id, checkpoint_sha256, model_sha256 and reason")
    if not isinstance(spec["parent_job_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec["parent_job_id"]):
        raise ValueError("invalid incremental parent job ID")
    for name in ("checkpoint_sha256", "model_sha256"):
        if not isinstance(spec[name], str) or not re.fullmatch("[0-9a-f]{64}", spec[name]):
            raise ValueError("invalid incremental " + name)
    if not isinstance(spec["reason"], str) or not spec["reason"].strip() or len(spec["reason"]) > 1000:
        raise ValueError("incremental reason is required, at most 1000 characters")
    if "update_policy" in spec:
        from dsnnml.domain.cnn_update import validate_cnn_update_policy

        if component != "CNNFieldEncoder":
            raise ValueError("update_policy is supported only for CNN candidates")
        validate_cnn_update_policy(spec["update_policy"], parameters)
    if "ewc" in spec:
        from dsnnml.domain.cnn_ewc import validate_cnn_ewc

        if component != "CNNFieldEncoder" or "transfer" in spec or "assessment" not in spec:
            raise ValueError("EWC requires same-architecture CNN and paired assessment")
        validate_cnn_ewc(spec["ewc"], parameters)
    if "assessment" in spec:
        from dsnnml.domain.candidate_assessment import validate_assessment

        validate_assessment(spec["assessment"], parameters, component)
    if "transfer" in spec:
        from dsnnml.domain.cnn_transfer import validate_cnn_transfer

        if component != "CNNFieldEncoder" or "update_policy" not in spec:
            raise ValueError("CNN transfer requires CNN component and explicit update_policy")
        validate_cnn_transfer(spec["transfer"], parameters)
