"""Explicit, bounded same-architecture CNN candidate EWC policy."""

import math

from dsnnml.domain.candidate_assessment import validate_assessment_artifact

MAX_SAMPLES = 1024
MAX_ELEMENTS = 1_000_000
MAX_BATCH_SIZE = 32


def validate_cnn_ewc(value, parameters=None):
    if not isinstance(value, dict) or set(value) != {"old_training_data", "lambda_ewc", "sample_count", "batch_size"}:
        raise ValueError("EWC requires old_training_data, lambda_ewc, sample_count and batch_size")
    strength = value["lambda_ewc"]
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength <= 0:
        raise ValueError("EWC strength must be finite and positive")
    for name, maximum in (("sample_count", MAX_SAMPLES), ("batch_size", MAX_BATCH_SIZE)):
        if type(value[name]) is not int or not 1 <= value[name] <= maximum:
            raise ValueError("invalid EWC " + name)
    validate_assessment_artifact(value["old_training_data"], parameters, role="ewc.old_training_data")
