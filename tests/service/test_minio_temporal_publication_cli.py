"""Live composition selection is independent of catalog component identity."""

import os
import subprocess
import sys

import pytest


def test_temporal_live_command_requires_explicit_cpu_before_any_side_effect(tmp_path):
    output = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent-config"), "--output", str(output),
        "--prefix", "acceptance/output-never-used/", "--expected-image", "not-an-image",
        "--execution-shape", "same_grid_temporal_v1"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
        text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "temporal shape requires --run-minimal-cpu" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("options,message", [
    ({"component": "LSTMBlackbox"}, "mutually exclusive"),
    ({"component": "FieldSurrogate"}, "mutually exclusive"),
    ({"component": "GNNTopologyModel"}, "mutually exclusive"),
    ({"execution_shape": "unqualified_temporal"}, "unsupported acceptance execution shape"),
])
def test_temporal_invalid_selection_refuses_before_docker_and_credentials(tmp_path, options, message):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    arguments = dict(execution_shape="same_grid_temporal_v1", run_minimal_cpu=True)
    arguments.update(options)
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-never-used/", expected_image="not-an-image", **arguments)
    assert not output.exists()


def test_same_grid_preparation_selection_retains_platform_and_prefix_guards(tmp_path):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "missing"), "--output", str(output),
        "--prefix", "not-an-acceptance-prefix", "--expected-image", "not-an-image",
        "--execution-shape", "same_grid_temporal_v1", "--run-minimal-cpu", "--preparation-failure"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
        text=True, encoding="utf-8", timeout=20)
    assert result.returncode == (1 if sys.platform == "linux" else 2)
    message = ("new bounded synthetic output prefix required" if sys.platform == "linux"
               else "temporal CPU acceptance requires Linux")
    assert message in result.stderr
    assert not output.exists()


@pytest.mark.skipif(sys.platform == "linux", reason="Windows refusal; Linux is the numerical acceptance host")
def test_temporal_cpu_refuses_nonlinux_before_any_side_effect(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="temporal CPU acceptance requires Linux"):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-never-used/", expected_image="not-an-image",
               execution_shape="same_grid_temporal_v1", run_minimal_cpu=True)
    assert not output.exists()


@pytest.mark.parametrize("component", [None, "LSTMBlackbox"])
def test_default_or_explicit_lstm_still_reaches_original_prefix_guard(tmp_path, component):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="new bounded synthetic output prefix required"):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="not-an-acceptance-prefix", expected_image="not-an-image", component=component)
    assert not output.exists()
