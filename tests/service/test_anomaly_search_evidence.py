"""Identity and checkpoint byte evidence; synthetic payloads are not trained models."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from dsnnml.service.anomaly_search_evidence import (
    search_identity,
    trial_checkpoint,
    validate_trial_record,
)
from dsnnml.service.anomaly_search_plan import anomaly_parameter_count, plan_anomaly_search
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


def test_identity_binds_plan_dataset_and_owned_values(tmp_path):
    source = context(tmp_path)
    candidates = plan_anomaly_search(source)
    expected = search_identity(source, "a" * 64, candidates)
    assert expected == search_identity(source, "a" * 64, candidates)
    assert expected["sha256"] != search_identity(source, "b" * 64, candidates)["sha256"]
    assert "service/anomaly_search_execution.py" in expected["value"]["implementation"]
    assert set(expected["value"]["packages"]) == {"torch", "numpy", "onnx", "onnxruntime"}
    candidates[0]["lr"] = .03
    assert expected["value"]["candidates"][0]["lr"] != .03
    assert expected["sha256"] != search_identity(source, "a" * 64, candidates)["sha256"]


def evidence(tmp_path):
    source = context(tmp_path)
    parameters = plan_anomaly_search(source)[0]
    trial = replace(source, execution_fingerprint="a" * 64)
    root = tmp_path / "evidence"
    store = RunCheckpointStore(root / "trial-001/checkpoints/in_progress", component=trial.component,
                               node_id=trial.node_id, execution_fingerprint=trial.execution_fingerprint)
    store.save({"synthetic": torch.ones(1)}, completed_epoch=parameters["epochs"])
    snapshot = trial_checkpoint(root, 1, trial, parameters)
    record = dict(trial=1, parameters=parameters, validation_standardized_mse=.1,
                  completed_epoch=parameters["epochs"], validation_samples=2,
                  trainable_parameter_count=anomaly_parameter_count(parameters), checkpoint=snapshot)
    return root, trial, parameters, record


def test_checkpoint_pins_real_files_and_expected_execution(tmp_path):
    root, trial, parameters, record = evidence(tmp_path)
    snapshot = record["checkpoint"]
    validate_trial_record(record, 1, parameters)
    assert trial_checkpoint(root, 1, trial, parameters, expected=snapshot) == snapshot
    with pytest.raises(ValueError, match="execution identity"):
        trial_checkpoint(root, 1, replace(trial, execution_fingerprint="b" * 64), parameters)
    checkpoint = root / "trial-001/checkpoints/in_progress" / snapshot["manifest"]["checkpoint_file"]
    with checkpoint.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="size mismatch"):
        trial_checkpoint(root, 1, trial, parameters, expected=snapshot)


@pytest.mark.parametrize("field,value", [("trial", True), ("completed_epoch", True),
    ("validation_standardized_mse", float("nan")), ("validation_standardized_mse", -1),
    ("validation_standardized_mse", 10 ** 1000), ("validation_samples", True),
    ("validation_samples", 1), ("trainable_parameter_count", 1)])
def test_bad_candidate_evidence_rejected(tmp_path, field, value):
    _, _, parameters, record = evidence(tmp_path)
    bad = deepcopy(record)
    bad[field] = value
    with pytest.raises(ValueError):
        validate_trial_record(bad, 1, parameters)
