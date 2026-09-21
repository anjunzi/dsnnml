import copy
import hashlib
from dataclasses import replace

import numpy as np
import onnx
import pandas as pd
import pytest
import torch

from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter
from dsnnml.service.lstm_candidate_assessment import compare_lstm_models
from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data
from dsnnml.service.lstm_snapshot import model_configuration
from dsnnml.training.parquet_data import ParquetDataConfig
from tests.service.test_lstm_snapshot import _model


def _dataset(tmp_path, rows=160):
    path = tmp_path / "trajectory.parquet"
    time = np.linspace(0, 3, rows)
    pd.DataFrame({"speed": 2 + np.sin(time), "fuel": 3 + np.cos(time), "thrust": np.full(rows, 4.)}).to_parquet(path)
    ref = {"artifact_id": "fixed-test", "uri": path.as_uri(), "kind": "dataset", "format": "parquet",
           "checksum": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
           "metadata": {"contract_id": "timeseries-supervised-v1", "dataset_version": "v1",
                        "input_variables": ["speed", "fuel"], "output_variables": ["thrust"]}}
    config = ParquetDataConfig("not-used", seq_len=4, stride=2, batch_size=4,
                               input_variables=["speed", "fuel"], output_variables=["thrust"])
    return ref, config, path


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = tmp_path_factory.mktemp("lstm-paired-onnx")
    torch.manual_seed(42)
    parent = _model()
    candidate = copy.deepcopy(parent)
    with torch.no_grad():
        candidate.output_proj.bias.add_(100)
    exporter = ONNXExporter(ONNXExportConfig(simplify=False, export_training_model=False))
    exporter.export(parent, root / "parent")
    exporter.export(candidate, root / "candidate")
    raw = [(root / name / "blackbox_step.onnx").read_bytes() for name in ("parent", "candidate")]
    for value in raw:
        onnx.checker.check_model(onnx.load_from_string(value))
    return parent, candidate, raw


def test_pair_matches_independent_torch_windows_and_reports_real_regression(tmp_path, models):
    parent, candidate, raw = models
    ref, config, path = _dataset(tmp_path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    result = compare_lstm_models(*raw, {"retention_data": ref, "adaptation_data": ref}, model_configuration(parent), config)
    assert result["state_reset"] == "each_window" and result["observation_unit"] == "window_step"
    assert result["overlapping_observations"] is True
    assert result["used_for_training_or_selection"] is False
    assert result["auto_publish"] is False and result["source_independence_verified"] is False
    with open_lstm_candidate_data(ref, config) as (_, loaders, _):
        inputs, targets = loaders[2].dataset.tensors
        with torch.no_grad():
            expected = [torch.sqrt(((model(inputs).double() - targets.double()) ** 2).mean()).item()
                        for model in (parent, candidate)]
    for role in result["datasets"].values():
        assert role["window_count"] == len(inputs)
        assert role["sample_count"] == len(inputs) * config.seq_len
        comparison = role["comparison"]["thrust"]
        np.testing.assert_allclose([comparison["parent_rmse"], comparison["candidate_rmse"]], expected, rtol=1e-5, atol=1e-5)
        assert comparison["observed_regression"] and comparison["rmse_gain"] < 0
        assert not comparison["statistical_significance_assessed"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_identical_models_match_and_non_test_changes_do_not_change_metrics(tmp_path, models):
    parent, _, raw = models
    ref, config, path = _dataset(tmp_path)
    spec = {"retention_data": ref, "adaptation_data": ref}
    first = compare_lstm_models(raw[0], raw[0], spec, model_configuration(parent), config)
    frame = pd.read_parquet(path)
    frame.loc[:100, "thrust"] += 10000
    frame.to_parquet(path)
    ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    second = compare_lstm_models(raw[0], raw[0], spec, model_configuration(parent), config)
    for role in first["datasets"]:
        assert first["datasets"][role]["parent_metrics"] == second["datasets"][role]["parent_metrics"]
        assert second["datasets"][role]["comparison"]["thrust"]["rmse_increase"] == 0
        assert not second["datasets"][role]["comparison"]["thrust"]["observed_regression"]


@pytest.mark.parametrize("problem", ["checksum", "version", "contract", "format", "axis", "blank_axis", "directory", "remote",
                                     "seq_len", "stride", "batch_size", "ratios", "empty_split", "nan", "missing_column"])
def test_candidate_reader_rejects_invalid_data_and_configuration(tmp_path, problem):
    ref, config, path = _dataset(tmp_path, rows=8 if problem == "empty_split" else 160)
    if problem == "checksum":
        ref["checksum"] = "sha256:" + "0" * 64
    elif problem == "version":
        ref["metadata"].pop("dataset_version")
    elif problem == "contract":
        ref["metadata"]["contract_id"] = "grid-supervised-v1"
    elif problem == "format":
        ref["format"] = "npz"
    elif problem in {"axis", "blank_axis"}:
        ref["metadata"]["input_variables"] = ["fuel", "speed"] if problem == "axis" else ["", "fuel"]
    elif problem == "directory":
        ref["uri"] = tmp_path.as_uri()
    elif problem == "remote":
        ref["uri"] = "s3://example/trajectory.parquet"
    elif problem in {"seq_len", "stride", "batch_size"}:
        config = replace(config, **{problem: 0})
    elif problem == "ratios":
        config = replace(config, train_ratio=float("nan"))
    elif problem in {"nan", "missing_column"}:
        frame = pd.read_parquet(path)
        if problem == "nan":
            frame.loc[0, "speed"] = np.nan
        else:
            frame = frame.drop(columns=["speed"])
        frame.to_parquet(path)
        ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises((ValueError, KeyError)):
        with open_lstm_candidate_data(ref, config):
            pytest.fail("invalid candidate data yielded")


def test_dataset_mutation_during_use_is_rejected(tmp_path):
    ref, config, path = _dataset(tmp_path)
    with pytest.raises(ValueError, match="changed during use"):
        with open_lstm_candidate_data(ref, config):
            path.write_bytes(path.read_bytes() + b"changed")


@pytest.mark.parametrize("kind", ["file", "footer", "windows"])
def test_limits_are_checked_before_window_allocation(tmp_path, monkeypatch, kind):
    from dsnnml.service import lstm_candidate_data
    from dsnnml.training import parquet_data

    ref, config, path = _dataset(tmp_path)
    if kind == "footer":
        monkeypatch.setattr(lstm_candidate_data, "MAX_FOOTER_BYTES", 1)
    elif kind == "file":
        monkeypatch.setattr(lstm_candidate_data, "MAX_DATA_BYTES", path.stat().st_size - 1)
    else:
        config = replace(config, seq_len=20, stride=1)
        monkeypatch.setattr(lstm_candidate_data, "MAX_DATA_BYTES", 10000)
    monkeypatch.setattr(parquet_data, "make_parquet_loaders", lambda config: pytest.fail("limit checked too late"))
    with pytest.raises(ValueError, match="(size budget|bounded|footer)"):
        with open_lstm_candidate_data(ref, config):
            pytest.fail("oversized data yielded")


def test_evaluation_can_be_cancelled_between_steps(tmp_path, models):
    parent, _, raw = models
    ref, config, _ = _dataset(tmp_path)
    calls = []

    def check(point):
        if point == "lstm_assessment_step":
            calls.append(point)
            raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        compare_lstm_models(*raw, {"retention_data": ref, "adaptation_data": ref}, model_configuration(parent), config, check=check)
    assert calls == ["lstm_assessment_step"]


@pytest.mark.parametrize("problem", ["axes", "window", "signature"])
def test_evaluation_rejects_incompatible_model_contract(tmp_path, models, problem):
    parent, _, raw = models
    ref, config, _ = _dataset(tmp_path)
    configuration = model_configuration(parent)
    if problem == "axes":
        configuration["input_variables"].reverse()
    elif problem == "window":
        configuration["seq_len"] += 1
    else:
        configuration["hidden_dims"] = [32]
    with pytest.raises(ValueError):
        compare_lstm_models(*raw, {"retention_data": ref, "adaptation_data": ref}, configuration, config)
