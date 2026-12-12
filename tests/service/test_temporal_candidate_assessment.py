import io

import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.temporal_candidate_assessment import compare_temporal_models
from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from dsnnml.training.temporal_field_training import evaluate_temporal_field
from tests.service.test_temporal_candidate_data import source
from tests.service.test_temporal_snapshot import FP, valid_payload  # noqa: F401
from tests.training.test_temporal_field_training import dataset


def export(model, *, input_name="history"):
    stream = io.BytesIO()
    torchscript_export(model, torch.zeros(1, 9), stream, opset_version=17, dynamo=False,
                      input_names=[input_name], output_names=["next_field"],
                      dynamic_axes={input_name: {0: "batch"}, "next_field": {0: "batch"}})
    return stream.getvalue()


@pytest.fixture(scope="module")
def parent_and_onnx(valid_payload):  # noqa: F811
    fit = validate_temporal_snapshot(valid_payload, node_id="lstm", execution_fingerprint=FP)
    return fit, export(fit.model)


def test_same_model_zero_difference_and_unique_targets(tmp_path, parent_and_onnx):
    parent, model = parent_and_onnx
    ref, parameters = source(tmp_path)
    report = compare_temporal_models(model, model, {role: ref.to_dict() for role in ("retention_data", "adaptation_data")},
                                      parameters, parent_fit=parent)
    expected = evaluate_temporal_field(parent, dataset(tmp_path))
    assert report["observation_unit"] == "next_field_target"
    assert not report["auto_publish"] and not report["recursive_rollout_assessed"]
    for result in report["datasets"].values():
        assert result["target_count"] == 3 and result["overlapping_histories"] is True
        assert result["comparison"]["pressure"]["rmse_increase"] == 0
        assert result["parent_metrics"] == result["candidate_metrics"]
        assert result["parent_metrics"]["aggregate_mse"] == pytest.approx(expected["aggregate_mse"], rel=1e-5)
        assert result["parent_metrics"]["per_variable"]["pressure"]["persistence_mse"] == pytest.approx(
            expected["per_variable"]["pressure"]["persistence_mse"])


def test_observed_regression_does_not_approve_model(tmp_path, parent_and_onnx):
    parent, model = parent_and_onnx
    ref, parameters = source(tmp_path)
    candidate = torch.nn.Linear(9, 3)
    with torch.no_grad():
        candidate.weight.zero_()
        candidate.bias.fill_(100)
    report = compare_temporal_models(model, export(candidate),
                                      {role: ref.to_dict() for role in ("retention_data", "adaptation_data")},
                                      parameters, parent_fit=parent)
    assert report["datasets"]["retention_data"]["comparison"]["pressure"]["observed_regression"]
    assert report["status"] == "review_required" and not report["production_approved"]


def test_wrong_onnx_signature_rejected(tmp_path, parent_and_onnx):
    parent, model = parent_and_onnx
    ref, parameters = source(tmp_path)
    with pytest.raises(ValueError, match="history-to-next-field"):
        compare_temporal_models(model, export(torch.nn.Linear(9, 3), input_name="conditions"),
                                {role: ref.to_dict() for role in ("retention_data", "adaptation_data")},
                                parameters, parent_fit=parent)


def test_cancellation_preserves_parent_modes(tmp_path, parent_and_onnx):
    parent, model = parent_and_onnx
    ref, parameters = source(tmp_path)
    parent.model.train()
    parent.model.network.eval()
    modes = [m.training for m in parent.model.modules()]

    def cancel(point):
        if point == "temporal_assessment_prediction":
            raise RuntimeError("cancel evaluation")

    with pytest.raises(RuntimeError, match="cancel evaluation"):
        compare_temporal_models(model, model, {role: ref.to_dict() for role in ("retention_data", "adaptation_data")},
                                parameters, parent_fit=parent, check=cancel)
    assert modes == [m.training for m in parent.model.modules()]
    parent.model.eval()


@pytest.mark.parametrize("problem", ["budget", "axes", "roles", "bytes"])
def test_invalid_assessment_refused_before_onnx_load(tmp_path, parent_and_onnx, monkeypatch, problem):
    import onnxruntime as ort

    import dsnnml.service.temporal_candidate_assessment as module

    parent, model = parent_and_onnx
    ref, parameters = source(tmp_path)
    spec = {role: ref.to_dict() for role in ("retention_data", "adaptation_data")}
    if problem == "budget":
        monkeypatch.setattr(module, "MAX_BATCH_ELEMENTS", 1)
    elif problem == "axes":
        parameters["point_ids"] = ["b", "a", "c"]
    elif problem == "roles":
        del spec["retention_data"]
    else:
        model = b""
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: pytest.fail("loaded invalid request"))
    with pytest.raises(ValueError):
        compare_temporal_models(model, model, spec, parameters, parent_fit=parent)
