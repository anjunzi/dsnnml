from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml._paths import io_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.transformer_anomaly import (
    TransformerAnomalyConfig,
    TransformerAnomalyDetector,
)
from dsnnml.service.anomaly_execution import execute_transformer_anomaly
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources


def _arrays():
    rng = np.random.default_rng(19)
    train = rng.normal(size=(12, 4, 2)).astype(np.float32)
    calibration = rng.normal(size=(6, 4, 2)).astype(np.float32)
    test = rng.normal(size=(6, 4, 2)).astype(np.float32)
    test[3:] += 8.0
    return {
        "train_windows": train,
        "calibration_windows": calibration,
        "test_windows": test,
        "test_labels": np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64),
    }


def _context(path: Path, *, arrays=None, parameters=None, long_path=False):
    if long_path:
        # Keep the shared SQLite parent short; stress Run-local temporary IO.
        path = path / ("w" * max(1, 134 - len(str(path)))) / ("r" * 99)
    path.mkdir(parents=True)
    data = path / "data.npz"
    np.savez_compressed(data, **(_arrays() if arrays is None else arrays))
    return NodeExecutionContext(
        component="TransformerAnomalyDetector",
        node_id="detector",
        stage_id="train",
        inputs={"training_data": ArtifactRef.from_local_file("anomaly-data", data, format="npz")},
        payload={
            "parameters": {
                "sensor_variables": ["temperature", "pressure"],
                "seq_len": 4,
                "d_model": 8,
                "n_heads": 2,
                "n_layers": 1,
                "ffn_dim": 16,
                "dropout": 0.0,
                "epochs": 1,
                "batch_size": 4,
                "threshold_quantile": 0.8,
                **(parameters or {}),
            }
        },
        runtime=NodeRuntimeResources.from_local_workspace("anomaly-run", path),
    )


def _checkpoint(result):
    with io_path(result.artifacts["checkpoint"]).open("rb") as stream:
        return torch.load(stream, map_location="cpu", weights_only=True)


def _scores(checkpoint, windows):
    model = TransformerAnomalyDetector(TransformerAnomalyConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    values = torch.as_tensor(windows, dtype=torch.float32)
    normalized = (values - checkpoint["normalization_mean"]) / checkpoint["normalization_scale"]
    with torch.no_grad():
        return model.anomaly_score(normalized).numpy()


@pytest.mark.parametrize("long_path", [False, True])
def test_execution_delivers_calibrated_onnx_and_honest_card(tmp_path, long_path):
    context = _context(tmp_path / "run", long_path=long_path)
    result = execute_transformer_anomaly(context)
    checkpoint = _checkpoint(result)
    session = ort.InferenceSession(str(io_path(result.artifacts["model"])), providers=["CPUExecutionProvider"])
    assert all(not path.startswith("\\\\?\\") for path in result.artifacts.values())
    for count in (1, 3):
        windows = _arrays()["test_windows"][-count:]
        expected_scores = _scores(checkpoint, windows)
        actual = session.run(None, {"windows": windows.reshape(count, -1)})[0]
        assert actual.shape == (count, 2)
        np.testing.assert_allclose(actual[:, 0], expected_scores, rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(actual[:, 1], expected_scores > checkpoint["threshold"])
        np.testing.assert_array_equal(actual[:, 1], actual[:, 0] > checkpoint["threshold"])

    card = json.loads(io_path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["architecture"] == "TransformerAnomalyDetector"
    assert card["extra"]["delivery_type"] == "offline_anomaly_detector"
    assert card["normalization"]["source"] == "train_windows_only"
    assert card["training"]["resume_supported"] is True
    assert card["training"]["resume_granularity"] == "completed_epoch"
    assert card["evaluation"]["source"] == "test_windows_only"
    assert card["evaluation"]["runtime"] == "onnxruntime_cpu"
    assert "scores" not in card["evaluation"]
    assert "labels" not in card["evaluation"]
    assert "scores" not in card["extra"]["calibration"]
    report = json.loads(io_path(result.artifacts["report"]).read_text(encoding="utf-8"))
    assert len(report["calibration"]["scores"]) == 6
    assert len(report["evaluation"]["scores"]) == 6
    assert report["evaluation"]["labels"] == [0, 0, 0, 1, 1, 1]
    assert set(result.metrics) == {"roc_auc", "f1", "precision", "recall", "false_positive_rate"}
    assert result.metrics["roc_auc"] == pytest.approx(1.0)
    assert result.output_artifacts["anomaly_scores"].format == "onnx"
    assert (context.runtime.local_workspace() / "card.json").is_file()


def test_test_data_cannot_change_weights_normalization_or_calibration(tmp_path):
    original = execute_transformer_anomaly(_context(tmp_path / "original"))
    changed_arrays = _arrays()
    changed_arrays["test_windows"] *= 25
    changed_arrays["test_labels"] = 1 - changed_arrays["test_labels"]
    changed = execute_transformer_anomaly(_context(tmp_path / "changed", arrays=changed_arrays))
    first, second = _checkpoint(original), _checkpoint(changed)
    for name, value in first["state_dict"].items():
        assert torch.equal(value, second["state_dict"][name]), name
    assert torch.equal(first["normalization_mean"], second["normalization_mean"])
    assert torch.equal(first["normalization_scale"], second["normalization_scale"])
    assert first["threshold"] == second["threshold"]
    expected = np.quantile(_scores(first, _arrays()["calibration_windows"]), 0.8)
    assert first["threshold"] == pytest.approx(expected, rel=2e-5)


def test_calibration_changes_threshold_without_retraining(tmp_path):
    original = execute_transformer_anomaly(_context(tmp_path / "original"))
    arrays = _arrays()
    arrays["calibration_windows"] += 20
    changed = execute_transformer_anomaly(_context(tmp_path / "changed", arrays=arrays))
    first, second = _checkpoint(original), _checkpoint(changed)
    for name, value in first["state_dict"].items():
        assert torch.equal(value, second["state_dict"][name]), name
    assert torch.equal(first["normalization_scale"], second["normalization_scale"])
    assert second["threshold"] > first["threshold"] * 10


def test_constant_training_sensor_uses_unit_scale_and_tied_auc(tmp_path):
    arrays = _arrays()
    for name in ("train_windows", "calibration_windows", "test_windows"):
        arrays[name][:] = np.asarray([12.0, -4.0], dtype=np.float32)
    arrays["calibration_windows"] += 50.0
    result = execute_transformer_anomaly(
        _context(
            tmp_path / "constant",
            arrays=arrays,
            parameters={"batch_size": 6},
        )
    )
    checkpoint = _checkpoint(result)
    torch.testing.assert_close(checkpoint["normalization_mean"], torch.tensor([12.0, -4.0]))
    torch.testing.assert_close(checkpoint["normalization_scale"], torch.ones(2))
    assert result.metrics == {
        "roc_auc": 0.5,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "false_positive_rate": 0.0,
    }


@pytest.mark.parametrize(
    "point",
    [
        "anomaly_before_training",
        "anomaly_batch",
        "anomaly_before_calibration",
        "anomaly_before_export",
    ],
)
def test_cancellation_does_not_publish_model_or_card(tmp_path, point):
    class StopAtPoint(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            if safe_point == point:
                self.request("test stop")
            super().raise_if_requested(safe_point)

    context = _context(tmp_path / "canceled")
    context.cancellation_token = StopAtPoint()
    with pytest.raises(CancellationRequested) as stopped:
        execute_transformer_anomaly(context)
    assert stopped.value.safe_point == point
    assert not (context.runtime.local_workspace() / "card.json").exists()
    assert not (context.runtime.local_workspace() / "onnx" / "blackbox_step.onnx").exists()


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"unknown": 1}, "unknown"),
        ({"sensor_variables": []}, "sensor_variables"),
        ({"sensor_variables": ["a", " a "]}, "sensor_variables"),
        ({"sensor_variables": ["a"]}, "sensor_variables"),
        ({"seq_len": 1}, "seq_len"),
        ({"seq_len": 5}, "seq_len"),
        ({"seq_len": True}, "seq_len"),
        ({"epochs": 0}, "epochs"),
        ({"d_model": 7}, "d_model"),
        ({"n_heads": 0}, "n_heads"),
        ({"dropout": float("nan")}, "dropout"),
        ({"lr": float("inf")}, "lr"),
        ({"lr": True}, "lr"),
        ({"lr": "0.01"}, "lr"),
        ({"threshold_quantile": 1}, "threshold_quantile"),
        ({"seed": -1}, "seed"),
    ],
)
def test_invalid_parameters_fail_before_training(tmp_path, parameters, message):
    context = _context(tmp_path / "invalid", parameters=parameters)
    with pytest.raises(ValueError, match=message):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


def test_runtime_overrides_are_not_silently_ignored(tmp_path):
    context = _context(tmp_path / "overridden")
    context.runtime.metadata["overrides"] = {"epochs": 2}
    with pytest.raises(ValueError, match="overrides"):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


def test_npz_media_type_matches_the_dataset_preflight_contract(tmp_path):
    context = _context(tmp_path / "media-type")
    context.inputs["training_data"] = ArtifactRef.from_value(
        {
            **context.inputs["training_data"].to_dict(),
            "format": "application/npz",
        }
    )
    with pytest.raises(ValueError, match="format must be npz"):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


@pytest.mark.parametrize("point", ["anomaly_onnx_validation", "anomaly_after_export"])
@pytest.mark.parametrize("long_path", [False, True])
def test_cancel_during_export_cleans_temporary_model_and_keeps_existing_model(tmp_path, point, long_path):
    class StopAtPoint(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            if safe_point == point:
                self.request("stop export")
            super().raise_if_requested(safe_point)

    context = _context(tmp_path / "export-cancel", long_path=long_path)
    context.cancellation_token = StopAtPoint()
    output = context.runtime.local_workspace() / "onnx" / "blackbox_step.onnx"
    io_path(output.parent).mkdir()
    io_path(output).write_bytes(b"previously published model")
    with pytest.raises(CancellationRequested):
        execute_transformer_anomaly(context)
    assert io_path(output).read_bytes() == b"previously published model"
    assert [path.name for path in io_path(output.parent).iterdir()] == [output.name]
    assert not list(context.runtime.local_workspace().glob("anomaly-data-*"))
