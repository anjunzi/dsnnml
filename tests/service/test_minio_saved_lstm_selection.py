"""Saved LSTM real-acceptance scope is explicit before external side effects."""

import os
import subprocess
import sys

import pytest

from scripts.verify_minio_publication import validate_selection


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only numerical acceptance entry")
@pytest.mark.parametrize("variant", [None, "custom1d", "custom2d", "custom3d"])
@pytest.mark.parametrize("window", ["reply", "preparation", "exit", "three_generations"])
def test_saved_lstm_scope_selects_four_sources_and_four_windows(variant, window):
    assert validate_selection(None, "cnn_temporal_v1", True, window == "preparation",
                              service_exit=window in {"exit", "three_generations"},
                              publication_generations=3 if window == "three_generations" else 2,
                              cnn_variant=variant, cnn_saved_lstm=True) is None


@pytest.mark.parametrize("changes", [
    {"component": "LSTMBlackbox"}, {"execution_shape": "same_grid_temporal_v1"},
    {"execution_shape": None}, {"run_minimal_cpu": False}, {"graph_variant": "gat-no-pinn"},
    {"cnn_variant": "saved_lstm"}, {"preparation_failure": True, "service_exit": True},
    {"publication_generations": 3}, {"publication_generations": 4, "service_exit": True},
    {"cnn_saved_lstm": "true"}, {"cnn_saved_lstm": 1}, {"cnn_saved_lstm": None},
])
def test_saved_lstm_does_not_borrow_other_target_or_ambiguous_flag(changes):
    arguments = dict(component=None, execution_shape="cnn_temporal_v1", run_minimal_cpu=True,
                     preparation_failure=False, cnn_variant=None, cnn_saved_lstm=True)
    arguments.update(changes)
    with pytest.raises(ValueError):
        validate_selection(**arguments)


@pytest.mark.parametrize("options", [[], ["--execution-shape", "same_grid_temporal_v1", "--run-minimal-cpu"]])
def test_saved_lstm_cli_rejects_wrong_shape_or_missing_cpu_before_external_access(tmp_path, options):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent"), "--output", str(output),
        "--prefix", "acceptance/output-unused-saved-lstm/", "--expected-image", "not-an-image",
        "--cnn-saved-lstm", *options], env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "cnn-saved-lstm requires explicit CNN temporal CPU acceptance" in result.stderr
    assert not output.exists()


def test_saved_lstm_cli_help_names_separate_v6_without_expanding_default():
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication", "--help"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stderr
    assert "--cnn-saved-lstm" in result.stdout and "Separate v6 saved LSTM" in result.stdout
    assert "v4 frozen CNN/LSTM" in result.stdout and "Separate v5 custom CNN" in result.stdout
