"""Flat evidence for inherited training; never relabel it as ordinary fitting."""

import copy
import re

from dsnnml.training.field_candidate_identity import validate_field_training_evidence

INHERITED_SCHEMA = "condition-field-inherited-v1"
FROZEN_POLICY = "frozen_parent_pod_rbf_and_normalization"
WINDOW_EVALUATION = "optional_paired_test_windows_zero_state"


def inherited_field_evidence(payload):
    """Extract current data evidence from an already validated candidate artifact.

    No ancestry is embedded: the artifact retains one original root-fit record,
    while this evidence identifies the immediate parent's own training data.
    This extraction alone does not authenticate an artifact or its producer.
    """
    evidence = copy.deepcopy(payload["root_fit"]["training_evidence"])
    evidence.update(schema=INHERITED_SCHEMA, rows=payload["candidate_rows"],
        dataset_fingerprint=copy.deepcopy(payload["context"]["dataset_fingerprint"]),
        normalization_policy=FROZEN_POLICY, evaluation_mode=WINDOW_EVALUATION,
        frozen_fit_identity=payload["frozen_identity"])
    return evidence


def validate_field_source_evidence(evidence, config):
    """Validate ordinary or inherited source metadata without fitting anything."""
    if not isinstance(evidence, dict):
        raise ValueError("invalid FieldSurrogate source evidence")
    if evidence.get("schema") != INHERITED_SCHEMA:
        return validate_field_training_evidence(evidence, config, stride=evidence.get("stride"))
    identity = evidence.get("frozen_fit_identity")
    if (evidence.get("normalization_policy") != FROZEN_POLICY
            or evidence.get("evaluation_mode") != WINDOW_EVALUATION
            or not isinstance(identity, str) or re.fullmatch("[0-9a-f]{64}", identity) is None):
        raise ValueError("invalid FieldSurrogate inherited source policy")
    # Reuse strict axes, split, key-set and byte-budget validation, not the
    # ordinary producer semantics. This temporary view is never persisted.
    view = copy.deepcopy(evidence)
    view.pop("frozen_fit_identity")
    view.update(schema="condition-field-training-v1",
        normalization_policy="all_training_rows_sample_std_clamped_1e-6",
        evaluation_mode="continuous_test_zero_initial_state")
    return validate_field_training_evidence(view, config, stride=evidence.get("stride"))
