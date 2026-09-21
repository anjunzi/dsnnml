import copy

import pytest

from dsnnml.training.field_candidate_identity import (
    field_training_evidence,
    validate_field_training_evidence,
)
from tests.training.test_field_candidate_identity import data


def valid():
    config = {"seq_len": 3, "cond_variables": ["a", "b"], "field_variables": ["pressure"],
              "cond_dim": 2, "n_vars": 1, "coarse_dim": 3, "dense_dim": 4, "coord_dim": 2}
    evidence = field_training_evidence(data(), sequence_length=3, stride=5,
                                      condition_variables=config["cond_variables"], field_variables=config["field_variables"])
    return evidence, config


def test_current_training_semantics_and_no_mutation():
    evidence, config = valid()
    before = copy.deepcopy(evidence)
    assert validate_field_training_evidence(evidence, config, stride=5) == 28
    assert evidence == before
    assert evidence["normalization_policy"] == "all_training_rows_sample_std_clamped_1e-6"
    assert evidence["evaluation_mode"] == "continuous_test_zero_initial_state"


@pytest.mark.parametrize("key,value", [("schema", "1.0"), ("rows", True), ("rows", 41),
    ("stride", True), ("sequence_length", 2), ("coarse_nodes", 2), ("dense_nodes", 5),
    ("coordinate_dimensions", True), ("condition_variables", ["b", "a"]), ("field_variables", ["t"]),
    ("normalization_policy", "candidate_refit"), ("training_objective", "dense_field_mse"),
    ("evaluation_mode", "observed_history_one_step")])
def test_evidence_tampering_rejected(key, value):
    evidence, config = valid()
    evidence[key] = value
    with pytest.raises(ValueError):
        validate_field_training_evidence(evidence, config, stride=5)


@pytest.mark.parametrize("key", ["kind", "sha256", "training_sha256", "fit_sha256", "spatial_sha256", "split_sha256"])
def test_fingerprint_structure_rejected(key):
    evidence, config = valid()
    evidence["dataset_fingerprint"][key] = "invalid"
    with pytest.raises(ValueError, match="fingerprint"):
        validate_field_training_evidence(evidence, config, stride=5)


def test_missing_evidence_not_inferred_and_budget_checked(monkeypatch):
    import dsnnml.training.field_candidate_identity as module

    evidence, config = valid()
    with pytest.raises(ValueError):
        validate_field_training_evidence({}, config, stride=5)
    monkeypatch.setattr(module, "MAX_FIELD_BYTES", 1)
    with pytest.raises(ValueError, match="budget"):
        validate_field_training_evidence(evidence, config, stride=5)


@pytest.mark.parametrize("key", ["seq_len", "cond_dim", "n_vars", "coarse_dim", "dense_dim", "coord_dim"])
def test_configuration_integer_fields_are_strict(key):
    evidence, config = valid()
    config[key] = float(config[key])
    with pytest.raises(ValueError):
        validate_field_training_evidence(evidence, config, stride=5)


def test_huge_row_count_rejected_before_split_arithmetic():
    evidence, config = valid()
    evidence["rows"] = 10**1000
    with pytest.raises(ValueError, match="budget"):
        validate_field_training_evidence(evidence, config, stride=5)
