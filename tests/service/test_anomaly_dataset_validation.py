from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]


def _arrays():
    rng = np.random.default_rng(42)
    return {
        "train_windows": rng.normal(size=(4, 8, 3)),
        "calibration_windows": rng.normal(size=(2, 8, 3)),
        "test_windows": rng.normal(size=(4, 8, 3)),
        "test_labels": np.array([0, 1, 0, 1]),
    }


def _save(tmp_path, arrays):
    path = tmp_path / "anomaly.npz"
    np.savez(path, **arrays)
    return path


def test_anomaly_loader_preserves_preassigned_splits_and_normalizes_runtime_dtypes(tmp_path):
    from dsnnml.training.anomaly_data import load_anomaly_dataset

    arrays = _arrays()
    data = load_anomaly_dataset(
        _save(tmp_path, arrays),
        {"seq_len": 8, "sensor_variables": ["a", "b", "c"]},
    )

    assert (data.seq_len, data.n_sensors) == (8, 3)
    for name in ("train_windows", "calibration_windows", "test_windows"):
        actual = getattr(data, name)
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, arrays[name], rtol=1e-6)
    assert data.test_labels.dtype == np.int64
    np.testing.assert_array_equal(data.test_labels, [0, 1, 0, 1])


@pytest.mark.parametrize(("member", "replacement"), [
    ("train_windows", np.array(1.0)),
    ("train_windows", np.zeros((1, 8, 3))),
    ("calibration_windows", np.zeros((1, 8, 3))),
    ("calibration_windows", np.zeros((2, 7, 3))),
    ("test_windows", np.zeros((4, 8, 0))),
    ("train_windows", np.ones((4, 8, 3), dtype=bool)),
    ("train_windows", np.full((4, 8, 3), "1")),
    ("train_windows", np.ones((4, 8, 3), dtype=complex)),
    ("train_windows", np.full((4, 8, 3), np.inf)),
    ("train_windows", np.full((4, 8, 3), 1e100)),
    ("test_labels", np.array([[0], [1], [0], [1]])),
    ("test_labels", np.array([0, 1, 0])),
    ("test_labels", np.array([0, 1, 2, 0])),
    ("test_labels", np.array([0, 0, 0, 0])),
    ("test_labels", np.array([0, 1, 0.5, 1])),
    ("test_labels", np.array([False, True, False, True])),
])
def test_anomaly_loader_rejects_contract_violations_before_training(tmp_path, member, replacement):
    from dsnnml.training.anomaly_data import AnomalyDatasetError, load_anomaly_dataset

    arrays = _arrays()
    arrays[member] = replacement
    with pytest.raises(AnomalyDatasetError):
        load_anomaly_dataset(_save(tmp_path, arrays))


def test_anomaly_loader_reports_missing_required_member(tmp_path):
    from dsnnml.training.anomaly_data import AnomalyDatasetError, load_anomaly_dataset

    arrays = _arrays()
    arrays.pop("test_labels")
    with pytest.raises(AnomalyDatasetError) as error:
        load_anomaly_dataset(_save(tmp_path, arrays))
    assert error.value.code == "DATASET_MEMBER_MISSING"


@pytest.mark.parametrize("parameters", [
    {"seq_len": 7}, {"seq_len": True}, {"seq_len": None},
    {"sensor_variables": ["a", "b"]}, {"sensor_variables": ["a", "b", " a "]},
    {"sensor_variables": ["a", "b", " "]}, {"sensor_variables": "a,b,c"},
])
def test_anomaly_loader_checks_explicit_model_binding_parameters(tmp_path, parameters):
    from dsnnml.training.anomaly_data import AnomalyDatasetError, load_anomaly_dataset

    with pytest.raises(AnomalyDatasetError) as error:
        load_anomaly_dataset(_save(tmp_path, _arrays()), parameters)
    assert error.value.category == "training_fit"


def test_anomaly_preflight_reuses_dataset_contract_and_discloses_semantic_limits(tmp_path):
    from dsnnml.service.dataset_validation import validate_dataset_artifact

    path = _save(tmp_path, _arrays())
    report = validate_dataset_artifact(
        "window-anomaly-v1",
        {"artifact_id": "anomaly-test", "uri": str(path), "format": "npz"},
        {"seq_len": 8, "sensor_variables": ["a", "b", "c"]},
    )

    assert report.valid
    assert report.observed["seq_len"] == 8
    assert report.observed["n_sensors"] == 3
    assert report.observed["split_windows"] == {"train": 4, "calibration": 2, "test": 4}
    assert {item.code for item in report.findings} == {"DATASET_ANOMALY_SEMANTICS_UNVERIFIED"}
    assert report.findings[0].severity == "warning"


def test_anomaly_preflight_http_distinguishes_quality_and_training_fit(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    path = _save(tmp_path, _arrays())
    payload = {
        "contract_id": "window-anomaly-v1",
        "artifact": {"artifact_id": "anomaly-http", "uri": str(path), "format": "npz"},
    }
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        quality = client.post("/datasets/validate", json=payload)
        mismatch = client.post(
            "/datasets/validate", json={**payload, "parameters": {"seq_len": 7}}
        )

    assert quality.status_code == 200
    assert quality.json()["valid"]
    assert {item["code"] for item in quality.json()["findings"]} == {
        "DATASET_ANOMALY_SEMANTICS_UNVERIFIED", "TRAINING_WINDOW_NOT_PROVIDED",
        "TRAINING_BINDING_NOT_PROVIDED",
    }
    assert mismatch.status_code == 200
    assert not mismatch.json()["valid"]
    assert mismatch.json()["findings"][0]["code"] == "TRAINING_WINDOW_LENGTH_MISMATCH"
    assert mismatch.json()["findings"][0]["category"] == "training_fit"


def test_anomaly_sample_generator_is_reproducible_and_matches_committed_data(tmp_path):
    import json

    from scripts.generate_minimal_anomaly_dataset import generate

    generated = generate(tmp_path / "generated", seed=42)
    repeated = generate(tmp_path / "repeated", seed=42)
    sample = ROOT / "sample_data/minimal_transformer_anomaly/anomaly_windows_minimal.npz"
    assert generated["dataset"].read_bytes() == repeated["dataset"].read_bytes()
    with np.load(generated["dataset"], allow_pickle=False) as actual, np.load(
        sample, allow_pickle=False
    ) as committed:
        assert set(actual.files) == set(committed.files)
        for name in actual.files:
            np.testing.assert_allclose(actual[name], committed[name], rtol=1e-6, atol=1e-7)
    report = json.loads(generated["validation"].read_text(encoding="utf-8"))
    manifest = json.loads(generated["manifest"].read_text(encoding="utf-8"))
    assert report["valid"]
    assert report["artifact_checksum"] == manifest["checksum"]
