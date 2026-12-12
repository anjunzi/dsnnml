"""Observe the real CLI entry in an independent Python process, before effects."""

import json
import os
import subprocess
import sys

import pytest


def run_guard(tmp_path, mode, options=()):
    protected = tmp_path / "protected"
    protected.mkdir()
    (protected / "synthetic-secret").write_text("synthetic-credential-must-not-be-read", encoding="utf-8")
    output = tmp_path / "must-not-exist"
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("AWS_") and key != "BOTO_CONFIG"}
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                       AWS_SHARED_CREDENTIALS_FILE=str(protected / "synthetic-secret"),
                       AWS_CONFIG_FILE=str(protected / "synthetic-secret"),
                       BOTO_CONFIG=str(protected / "synthetic-secret"))
    result = subprocess.run([sys.executable, "-B", "-m", "tests.deployment.minio_cli_guard_probe",
        mode, str(protected), "--config", str(protected), "--output", str(output),
        "--prefix", "acceptance/output-unused-guard/", "--expected-image", "not-an-image", *options],
        env=environment, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert not output.exists()
    assert "synthetic-credential-must-not-be-read" not in result.stdout + result.stderr
    lines = [line for line in result.stderr.splitlines() if line.startswith("DSNNML_GUARD=")]
    assert len(lines) == 1, result.stderr
    return result, json.loads(lines[0].split("=", 1)[1])


def test_guard_detects_attempted_credential_read_before_exposing_bytes(tmp_path):
    result, receipt = run_guard(tmp_path, "credential")
    assert result.returncode == 93
    assert receipt == {"observed": ["protected_open"], "entry_started": False}


@pytest.mark.parametrize("mode,category", [
    ("connect", "socket.connect"),
    ("dns", "socket.getaddrinfo"),
    ("process", "subprocess.Popen"),
    ("sdk", "sdk_client"),
    ("model", "model_import"),
])
def test_guard_sensitivity_at_external_boundaries(tmp_path, mode, category):
    result, receipt = run_guard(tmp_path, mode)
    assert result.returncode == 93, result.stderr
    assert receipt == {"observed": [category], "entry_started": False}


@pytest.mark.parametrize("options,message", [
    (["--preparation-failure"], "--preparation-failure requires --run-minimal-cpu"),
    (["--execution-shape", "same_grid_temporal_v1"], "temporal shape requires --run-minimal-cpu"),
    (["--execution-shape", "cnn_temporal_v1"], "temporal shape requires --run-minimal-cpu"),
    (["--component", "FieldSurrogate"], "field component requires --run-minimal-cpu"),
    (["--component", "GNNTopologyModel"], "field component requires --run-minimal-cpu"),
    *[(["--component", "GNNTopologyModel", "--graph-variant", variant],
       "field component requires --run-minimal-cpu")
      for variant in ("gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars")],
    (["--service-exit"], "service-exit requires --run-minimal-cpu"),
    (["--publication-generations", "3"], "three publication generations require --service-exit"),
    (["--preparation-failure", "--service-exit"], "mutually exclusive"),
    (["--cnn-variant", "custom1d"], "cnn-variant requires explicit CNN temporal CPU"),
    (["--cnn-saved-lstm"], "cnn-saved-lstm requires explicit CNN temporal CPU"),
    (["--graph-saved-gnn"], "graph-saved-gnn requires explicit GNN variant CPU"),
    (["--graph-derived-pod"], "graph-derived-pod requires explicit GNN variant CPU"),
    (["--component", "GNNTopologyModel", "--graph-variant", "sage-automatic",
      "--run-minimal-cpu"], "unsupported graph acceptance variant"),
    (["--component", "GNNTopologyModel", "--graph-variant", "sage-no-pinn",
      "--run-minimal-cpu", "--graph-derived-pod", "--graph-saved-gnn"],
     "graph-derived-pod requires explicit GNN variant CPU"),
])
def test_real_cli_refuses_invalid_selection_before_observed_boundaries(tmp_path, options, message):
    result, receipt = run_guard(tmp_path, "entry", options)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert receipt == {"observed": [], "entry_started": True}


@pytest.mark.parametrize("target", [
    ["--component", "FieldSurrogate"],
    ["--component", "GNNTopologyModel"],
    ["--execution-shape", "same_grid_temporal_v1"],
    ["--execution-shape", "cnn_temporal_v1"],
])
def test_real_cli_prefix_or_platform_refusal_before_observed_boundaries(tmp_path, target):
    result, receipt = run_guard(tmp_path, "entry", [*target, "--run-minimal-cpu",
        "--preparation-failure", "--prefix", "not-an-acceptance-prefix"])
    assert result.returncode == (1 if sys.platform == "linux" else 2), result.stderr
    assert ("new bounded synthetic output prefix" if sys.platform == "linux"
            else "CPU acceptance requires Linux") in result.stderr
    assert receipt == {"observed": [], "entry_started": True}


def test_real_cli_help_does_not_cross_observed_boundaries(tmp_path):
    result, receipt = run_guard(tmp_path, "entry", ["--help"])
    assert result.returncode == 0, result.stderr
    for label in ("v4 frozen CNN/LSTM", "v5 custom CNN", "v6 saved LSTM", "v7 saved GNN", "v8 derived POD"):
        assert label in result.stdout
    assert receipt == {"observed": [], "entry_started": True}


def test_valid_selection_reaches_guarded_docker_boundary_without_launching_it(tmp_path):
    result, receipt = run_guard(tmp_path, "entry")
    assert result.returncode == 93, result.stderr
    assert receipt == {"observed": ["subprocess.Popen"], "entry_started": True}
