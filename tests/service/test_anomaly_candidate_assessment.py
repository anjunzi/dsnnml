import copy
import hashlib

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.anomaly_candidate_assessment import compare_anomaly_models
from dsnnml.service.anomaly_candidate_data import open_anomaly_candidate_data

PARAMETERS = {"seq_len": 4, "sensor_variables": ["temperature", "pressure"]}


def _artifact(path, *, values=(1., 2., 3., 4.), arrays=None):
    if arrays is None:
        arrays = {"train_windows": np.ones((2, 4, 2), dtype=np.float32),
                  "calibration_windows": np.ones((2, 4, 2), dtype=np.float32),
                  "test_windows": np.broadcast_to(np.array(values, dtype=np.float32)[:, None, None], (4, 4, 2)).copy(),
                  "test_labels": np.array([0, 0, 1, 1], dtype=np.int64)}
    np.savez_compressed(path, **arrays)
    return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
        "contract_id": "window-anomaly-v1", "dataset_version": path.stem,
        "sensor_variables": PARAMETERS["sensor_variables"],
    }).to_dict()


def _model(path, threshold, *, width=8, wrong_name=False):
    class Detector(torch.nn.Module):
        def forward(self, windows):
            score = windows.square().mean(dim=1)
            return torch.stack((score, (score > threshold).to(score.dtype)), dim=1)
    name = "wrong" if wrong_name else "windows"
    torchscript_export(Detector().eval(), torch.zeros(1, width), str(path), input_names=[name],
                      output_names=["anomaly_results"], dynamic_axes={name: {0: "batch"}, "anomaly_results": {0: "batch"}})
    return path.read_bytes()


@pytest.fixture
def pair(tmp_path):
    parent, child = _model(tmp_path / "parent.onnx", 5.), _model(tmp_path / "child.onnx", 10.)
    spec = {"retention_data": _artifact(tmp_path / "old.npz"),
            "adaptation_data": _artifact(tmp_path / "new.npz", values=(2., 3., 4., 5.))}
    return parent, child, spec


def _compare(pair, **kwargs):
    return compare_anomaly_models(*pair, PARAMETERS, parent_threshold=5., candidate_threshold=10., **kwargs)


def test_reports_real_retention_loss_and_adaptation_gain_at_own_thresholds(pair, tmp_path):
    report = _compare(pair, workspace=tmp_path)
    old, new = report["datasets"]["retention_data"], report["datasets"]["adaptation_data"]
    assert old["parent_metrics"]["recall"] == 1.
    assert old["candidate_metrics"]["recall"] == .5
    assert old["comparison"]["recall"]["observed_regression"]
    assert new["parent_metrics"]["false_positive_rate"] == .5
    assert new["candidate_metrics"]["false_positive_rate"] == 0.
    assert new["comparison"]["false_positive_rate"]["improvement"] == .5
    assert old["candidate_confusion_matrix"] == {"true_positive": 1, "false_positive": 0,
                                                   "true_negative": 2, "false_negative": 1}
    assert old["sample_count"] == old["window_count"] == 4
    assert report["thresholds"] == {"parent": 5., "candidate": 10.}
    assert report["model_sha256"]["parent"] == hashlib.sha256(pair[0]).hexdigest()
    assert not report["auto_publish"] and not report["production_approved"]
    assert not report["used_for_training_or_selection"] and not report["source_independence_verified"]
    assert not list(tmp_path.glob("anomaly-data-*"))


def test_identical_model_has_zero_differences(pair):
    report = compare_anomaly_models(pair[0], pair[0], pair[2], PARAMETERS, parent_threshold=5., candidate_threshold=5.)
    for dataset in report["datasets"].values():
        assert all(value["value_change"] == 0 and not value["observed_regression"] for value in dataset["comparison"].values())


def test_train_and_calibration_values_do_not_change_test_metrics_or_thresholds(pair):
    before = _compare(pair)
    for role, ref in pair[2].items():
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path) as source:
            arrays = {key: source[key] for key in source.files}
        arrays["train_windows"] += 100
        arrays["calibration_windows"] += 1000
        pair[2][role] = _artifact(path, arrays=arrays)
    after = _compare(pair)
    assert before["thresholds"] == after["thresholds"]
    for role in before["datasets"]:
        for key in ("parent_metrics", "candidate_metrics", "comparison"):
            assert before["datasets"][role][key] == after["datasets"][role][key]
        assert before["datasets"][role]["dataset_fingerprint"] != after["datasets"][role]["dataset_fingerprint"]


@pytest.mark.parametrize("mutation", ["checksum", "axis", "version", "contract", "metadata", "unknown", "missing_member",
                                      "nan", "one_class", "shape"])
def test_invalid_assessment_is_rejected(pair, mutation):
    spec = pair[2]
    ref = spec["retention_data"]
    if mutation == "checksum":
        ref["checksum"] = "sha256:" + "0" * 64
    elif mutation == "axis":
        ref["metadata"]["sensor_variables"] = list(reversed(PARAMETERS["sensor_variables"]))
    elif mutation == "version":
        ref["metadata"].pop("dataset_version")
    elif mutation == "contract":
        ref["metadata"]["contract_id"] = "other"
    elif mutation == "metadata":
        ref["metadata"] = 42
    elif mutation == "unknown":
        spec["unknown"] = {}
    else:
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path) as source:
            arrays = {key: source[key] for key in source.files}
        if mutation == "missing_member":
            arrays.pop("train_windows")
        elif mutation == "nan":
            arrays["train_windows"][0, 0, 0] = float("nan")
        elif mutation == "one_class":
            arrays["test_labels"].fill(0)
        else:
            arrays["test_windows"] = arrays["test_windows"][:, :2]
        spec["retention_data"] = _artifact(path, arrays=arrays)
    with pytest.raises(ValueError):
        _compare(pair)


@pytest.mark.parametrize("problem", ["width", "name", "threshold", "empty_model"])
def test_model_contract_and_fixed_threshold_are_checked(pair, tmp_path, problem):
    parent, child, spec = pair
    if problem == "width":
        parent = _model(tmp_path / "wrong.onnx", 5., width=6)
    elif problem == "name":
        parent = _model(tmp_path / "wrong.onnx", 5., wrong_name=True)
    elif problem == "empty_model":
        parent = b""
    with pytest.raises(ValueError):
        compare_anomaly_models(parent, child, spec, PARAMETERS,
                               parent_threshold=0. if problem == "threshold" else 5., candidate_threshold=10.)


def test_cancel_during_inference_closes_all_dataset_maps(pair, tmp_path):
    def check(point):
        if point == "anomaly_assessment_batch":
            raise RuntimeError("cancel assessment")
    with pytest.raises(RuntimeError, match="cancel assessment"):
        _compare(pair, workspace=tmp_path, check=check)
    assert not list(tmp_path.glob("anomaly-data-*"))


def test_reader_rejects_mutation_and_cleans_maps(pair, tmp_path):
    ref = pair[2]["retention_data"]
    path = ArtifactRef.from_value(ref).local_path()
    with pytest.raises(ValueError, match="changed during use"):
        with open_anomaly_candidate_data(ref, PARAMETERS, workspace=tmp_path):
            path.write_bytes(b"changed")
    assert not list(tmp_path.glob("anomaly-data-*"))


@pytest.mark.parametrize("limit", ["file", "expanded", "windows"])
def test_reader_enforces_file_expansion_and_test_count_budgets(pair, monkeypatch, limit):
    from dsnnml.service import anomaly_candidate_data as reader

    ref = copy.deepcopy(pair[2]["retention_data"])
    if limit == "file":
        monkeypatch.setattr(reader, "MAX_DATA_BYTES", 1)
    elif limit == "windows":
        monkeypatch.setattr(reader, "MAX_TEST_WINDOWS", 1)
    else:
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path) as source:
            arrays = {key: source[key] for key in source.files}
        arrays["train_windows"] = np.zeros((1000, 4, 2), dtype=np.float32)
        ref = _artifact(path, arrays=arrays)
        monkeypatch.setattr(reader, "MAX_DATA_BYTES", path.stat().st_size + 1)
    with pytest.raises(ValueError, match="bounded|budget"):
        with open_anomaly_candidate_data(ref, PARAMETERS):
            pytest.fail("oversized data admitted")


def test_reader_checks_canonical_conversion_budget_and_cleans_scratch(pair, tmp_path, monkeypatch):
    from dsnnml.service import anomaly_candidate_data as reader

    path = tmp_path / "compact.npz"
    arrays = {"train_windows": np.zeros((1000, 4, 2), dtype=np.uint8),
              "calibration_windows": np.ones((2, 4, 2), dtype=np.uint8),
              "test_windows": np.ones((4, 4, 2), dtype=np.uint8),
              "test_labels": np.array([0, 0, 1, 1], dtype=np.int64)}
    ref = _artifact(path, arrays=arrays)
    monkeypatch.setattr(reader, "MAX_DATA_BYTES", 20000)
    with pytest.raises(ValueError, match="canonical arrays"):
        with open_anomaly_candidate_data(ref, PARAMETERS, workspace=tmp_path):
            pytest.fail("conversion budget ignored")
    assert not list(tmp_path.glob("anomaly-data-*"))


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -1., True])
def test_invalid_threshold_is_rejected_before_onnx_execution(pair, threshold):
    with pytest.raises(ValueError, match="thresholds"):
        compare_anomaly_models(*pair, PARAMETERS, parent_threshold=threshold, candidate_threshold=10.)


def test_real_trained_transformer_deliveries_match_independent_holdout_metrics(tmp_path):
    import onnxruntime as ort

    from dsnnml.service.anomaly_execution import execute_transformer_anomaly
    from tests.service.test_anomaly_api import _classification_metrics
    from tests.service.test_anomaly_execution import _arrays, _context

    parent = execute_transformer_anomaly(_context(tmp_path / "parent", parameters={"seed": 3}))
    child = execute_transformer_anomaly(_context(tmp_path / "child", parameters={"seed": 7}))
    parent_payload = torch.load(parent.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    child_payload = torch.load(child.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    from pathlib import Path
    models = [Path(result.artifacts["model"]).read_bytes() for result in (parent, child)]
    spec = {role: _artifact(tmp_path / (role + ".npz"), arrays=_arrays())
            for role in ("retention_data", "adaptation_data")}
    report = compare_anomaly_models(*models, spec, PARAMETERS, parent_threshold=parent_payload["threshold"],
                                    candidate_threshold=child_payload["threshold"], workspace=tmp_path)
    data = _arrays()
    for name, model in zip(("parent", "candidate"), models):
        prediction = ort.InferenceSession(model, providers=["CPUExecutionProvider"]).run(
            None, {"windows": data["test_windows"].reshape(6, 8)},
        )[0]
        expected = _classification_metrics(data["test_labels"], prediction)
        assert report["datasets"]["retention_data"][name + "_metrics"] == pytest.approx(expected)
