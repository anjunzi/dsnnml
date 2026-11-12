"""Pinned tiny files; model bytes intentionally opaque, no inference/training."""

import copy
import json

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.online_observation import assess_observation_artifacts


def sources(root):
    outputs = [{"name": "temperature", "unit": "K"}]
    path = root / "model.onnx"
    path.write_bytes(b"opaque model identity fixture, not a valid ONNX model")
    model = ArtifactRef.from_local_file("model-1", path, kind="model", format="onnx", version="v1",
        metadata={"contract_id": "online-model-reference-v1", "coordinate_frame": "sensor-site", "outputs": outputs}).to_dict()
    common = {"window_id": "window-1", "sample_ids": ["a", "b"], "outputs": outputs,
              "coordinate_frame": "sensor-site", "time_origin": "2026-10-01T00:00:00Z", "time_unit": "s"}
    def save(name, arrays, metadata):
        path = root / (name + ".npz")
        np.savez(path, **arrays)
        return ArtifactRef.from_local_file(name, path, kind="dataset", format="npz", version="v1", metadata=metadata).to_dict()
    obs = save("observations", {"predictions": np.array([[6.], [2.]]), "times_seconds": np.array([0., 1.]),
                               "error_scales": np.array([100.])},
        {**copy.deepcopy(common), "contract_id": "online-observation-window-v1",
         "model": {key: model[key] for key in ("artifact_id", "version", "checksum")},
         "scale_reference": {"reference_id": "nominal-temperature-scale", "version": "v1"}})
    labels = save("labels", {"targets": np.zeros((2, 1)), "times_seconds": np.array([0., 1.])},
        {**copy.deepcopy(common), "contract_id": "online-label-window-v1", "label_source": "calibrated-sensor-declaration"})
    return model, obs, labels


def test_pinned_alignment_report_reproducible_without_source_writes(tmp_path):
    refs = sources(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    report = assess_observation_artifacts(*refs, runtime_hours=10.)
    assert report == assess_observation_artifacts(*refs, runtime_hours=10.)
    assert report["metrics"]["mean_error"] == pytest.approx(.04)
    assert report["recommended_action"] == "online_finetune"
    assert report["source_binding_verified"]
    assert not report["prediction_model_execution_verified"]
    assert not report["model_format_verified"] and not report["execution_authorized"]
    assert not report["label_truth_verified"] and not report["sample_novelty_verified"]
    assert report["sources"]["labels"]["checksum"] == refs[2]["checksum"]
    json.dumps(report, allow_nan=False)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_absent_labels_keep_awaiting_status_and_pin_observations(tmp_path):
    model, obs, _ = sources(tmp_path)
    report = assess_observation_artifacts(model, obs, runtime_hours=10.)
    assert report["status"] == "awaiting_labels" and report["metrics"] is None
    assert set(report["sources"]) == {"model", "observations"}


@pytest.mark.parametrize("fault", ["model_version", "sample_order", "sample_duplicate", "unit", "time_origin",
    "timezone", "window", "scale_version", "metadata_extra", "missing_version", "remote"])
def test_declared_source_mismatches_are_rejected(tmp_path, fault):
    model, obs, labels = sources(tmp_path)
    if fault == "model_version":
        obs["metadata"]["model"]["version"] = "v2"
    elif fault == "sample_order":
        labels["metadata"]["sample_ids"].reverse()
    elif fault == "sample_duplicate":
        obs["metadata"]["sample_ids"] = ["a", "a"]
    elif fault == "unit":
        labels["metadata"]["outputs"][0]["unit"] = "C"
    elif fault == "time_origin":
        labels["metadata"]["time_origin"] = "2026-10-02T00:00:00Z"
    elif fault == "timezone":
        obs["metadata"]["time_origin"] = "2026-10-01T00:00:00"
    elif fault == "window":
        labels["metadata"]["window_id"] = "other"
    elif fault == "scale_version":
        obs["metadata"]["scale_reference"]["version"] = ""
    elif fault == "metadata_extra":
        labels["metadata"]["invented"] = True
    elif fault == "missing_version":
        model.pop("version")
    else:
        obs["uri"] = "https://example.invalid/observations.npz"
    with pytest.raises(ValueError):
        assess_observation_artifacts(model, obs, labels, runtime_hours=10.)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_source_bytes_are_verified_for_each_reference(tmp_path, which):
    refs = sources(tmp_path)
    ArtifactRef.from_value(refs[which]).local_path(verify_checksum=False).write_bytes(b"changed")
    with pytest.raises(ValueError):
        assess_observation_artifacts(*refs, runtime_hours=10.)


@pytest.mark.parametrize("fault", ["time_order", "time_alignment", "label_shape", "compressed"])
def test_numeric_contracts_reject_misalignment_and_compression(tmp_path, fault):
    refs = list(sources(tmp_path))
    index = 1 if fault == "time_order" else 2
    ref = ArtifactRef.from_value(refs[index])
    path = ref.local_path()
    with np.load(path) as source:
        arrays = {key: source[key] for key in source.files}
    if fault == "time_order":
        arrays["times_seconds"] = np.array([1., 0.])
    elif fault == "time_alignment":
        arrays["times_seconds"] = np.array([0., 2.])
    elif fault == "label_shape":
        arrays["targets"] = np.zeros((1, 1))
    (np.savez_compressed if fault == "compressed" else np.savez)(path, **arrays)
    refs[index] = ArtifactRef.from_local_file(ref.artifact_id, path, kind=ref.kind, format=ref.format,
                                             version=ref.version, metadata=ref.metadata).to_dict()
    with pytest.raises(ValueError):
        assess_observation_artifacts(*refs, runtime_hours=10.)


def test_source_replacement_during_assessment_is_rejected(tmp_path, monkeypatch):
    from dsnnml.service import online_observation

    refs = sources(tmp_path)
    original = online_observation.assess_online_window
    def replace_after(*args, **kwargs):
        report = original(*args, **kwargs)
        (tmp_path / "labels.npz").write_bytes(b"replaced during evaluation")
        return report
    monkeypatch.setattr(online_observation, "assess_online_window", replace_after)
    with pytest.raises(ValueError):
        assess_observation_artifacts(*refs, runtime_hours=10.)


def test_policy_and_provenance_change_assessment_identity(tmp_path):
    refs = sources(tmp_path)
    first = assess_observation_artifacts(*refs, runtime_hours=10.)
    refs[1]["metadata"]["scale_reference"]["version"] = "v2"
    second = assess_observation_artifacts(*refs, runtime_hours=10.)
    assert first["assessment_identity_sha256"] != second["assessment_identity_sha256"]
    assert first["metrics"] == second["metrics"]
