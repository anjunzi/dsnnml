"""Immutable parent identity for controlled CNN candidate training."""

import re


def validate_incremental(spec):
    if not isinstance(spec, dict) or set(spec) != {"parent_job_id", "checkpoint_sha256", "model_sha256", "reason"}:
        raise ValueError("incremental requires parent_job_id, checkpoint_sha256, model_sha256 and reason")
    if not isinstance(spec["parent_job_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec["parent_job_id"]):
        raise ValueError("invalid incremental parent job ID")
    for name in ("checkpoint_sha256", "model_sha256"):
        if not isinstance(spec[name], str) or not re.fullmatch("[0-9a-f]{64}", spec[name]):
            raise ValueError("invalid incremental " + name)
    if not isinstance(spec["reason"], str) or not spec["reason"].strip() or len(spec["reason"]) > 1000:
        raise ValueError("incremental reason is required, at most 1000 characters")
