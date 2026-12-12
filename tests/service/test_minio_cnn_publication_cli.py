"""Explicit CNN live selection refuses unsafe combinations before side effects."""

import os
import subprocess
import sys

import pytest


def test_cnn_live_command_requires_explicit_cpu_before_access(tmp_path):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent"), "--output", str(output),
        "--prefix", "acceptance/output-unused-cnn/", "--expected-image", "not-an-image",
        "--execution-shape", "cnn_temporal_v1"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
        text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "temporal shape requires --run-minimal-cpu" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("options,message", [
    ({"component": "LSTMBlackbox"}, "mutually exclusive"),
    ({"component": "FieldSurrogate"}, "mutually exclusive"),
    ({"component": "GNNTopologyModel"}, "mutually exclusive"),
    ({"execution_shape": "custom_cnn_temporal"}, "unsupported acceptance execution shape"),
])
def test_cnn_invalid_selection_refuses_before_docker_credentials_or_output(tmp_path, options, message):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    arguments = dict(execution_shape="cnn_temporal_v1", run_minimal_cpu=True)
    arguments.update(options)
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-unused-cnn/", expected_image="not-an-image", **arguments)
    assert not output.exists()


def test_cnn_selection_requires_linux_and_bounded_new_prefix(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "temporal CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="not-allowed",
               expected_image="not-an-image", execution_shape="cnn_temporal_v1", run_minimal_cpu=True)
    assert not output.exists()


def test_cnn_preparation_selection_requires_linux_and_bounded_new_prefix(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "temporal CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="not-allowed",
               expected_image="not-an-image", execution_shape="cnn_temporal_v1",
               run_minimal_cpu=True, preparation_failure=True)
    assert not output.exists()


def test_cnn_live_help_explains_separate_v4_composition():
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication", "--help"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stderr
    assert "cnn_temporal_v1" in result.stdout and "v4 frozen CNN/LSTM" in result.stdout
