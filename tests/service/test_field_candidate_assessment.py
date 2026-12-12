"""Real small CPU ONNX paired evaluation; no GPU or HTTP admission."""
import hashlib

import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.field_surrogate import FieldSurrogateStepWrapper
from dsnnml.service.field_candidate_assessment import compare_field_models
from tests.service.test_field_snapshot import fitted  # noqa: F401


@pytest.fixture
def evaluation(tmp_path, fitted):  # noqa: F811
    model, _, arrays, _ = fitted
    wrapper = FieldSurrogateStepWrapper(model).eval()
    destination = tmp_path / "field.onnx"
    with torch.random.fork_rng(devices=[]):
        torchscript_export(wrapper, wrapper.dummy_inputs(), str(destination), input_names=wrapper.input_names(),
                          output_names=wrapper.output_names(), opset_version=18, dynamo=False)
    data = tmp_path / "data.npz"
    np.savez(data, **arrays)
    artifact = {"artifact_id": "field-test", "uri": str(data), "kind": "dataset", "format": "npz",
                "checksum": "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest(),
                "metadata": {"contract_id": "temporal-field-surrogate-v1", "dataset_version": "v1",
                    "condition_variables": model.config.cond_variables, "field_variables": model.config.field_variables}}
    return model, arrays, destination.read_bytes(), artifact


def test_identical_models_compare_on_test_windows(evaluation):
    model, _, raw, artifact = evaluation
    report = compare_field_models(raw, raw, {"retention_data": artifact, "adaptation_data": artifact}, parent=model, stride=1)
    assert report["status"] == "review_required" and not report["production_approved"]
    assert not report["source_independence_verified"]
    for result in report["datasets"].values():
        assert result["window_count"] == 5 and result["window_timestep_count"] == 10
        assert result["overlapping_windows"]
        assert result["comparison"]["pressure"]["rmse_increase"] == 0
    # Independent PyTorch full-window reference verifies that ONNX h/c resets
    # per window, rather than carrying across overlapping test windows.
    errors = []
    with torch.no_grad():
        for start in range(34, 39):
            prediction = model.reconstruct(torch.from_numpy(evaluation[1]["conditions"][start:start + 2]).unsqueeze(0))
            errors.append((prediction.numpy().reshape(-1) - evaluation[1]["dense_fields"][start:start + 2].reshape(-1)).astype(np.float64))
    expected = np.sqrt(np.mean(np.concatenate(errors) ** 2))
    assert report["datasets"]["retention_data"]["parent_metrics"]["pressure"]["rmse"] == pytest.approx(expected, rel=1e-5)


def test_training_changes_do_not_affect_metrics(tmp_path, evaluation):
    model, arrays, raw, artifact = evaluation
    original = compare_field_models(raw, raw, {"retention_data": artifact, "adaptation_data": artifact}, parent=model, stride=1)
    changed = {key: value.copy() for key, value in arrays.items()}
    changed["conditions"][:28] += 100
    changed["dense_fields"][:28] += 100
    data = tmp_path / "changed.npz"
    np.savez(data, **changed)
    modified = {**artifact, "uri": str(data), "checksum": "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()}
    result = compare_field_models(raw, raw, {"retention_data": modified, "adaptation_data": artifact}, parent=model, stride=1)
    assert result["datasets"]["retention_data"]["parent_metrics"] == original["datasets"]["retention_data"]["parent_metrics"]


def test_assessment_cancellation_propagates(evaluation):
    model, _, raw, artifact = evaluation

    def cancel(point):
        if point == "field_assessment_test_step":
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        compare_field_models(raw, raw, {"retention_data": artifact, "adaptation_data": artifact}, parent=model, stride=1, check=cancel)
