"""Explicit v7 target selection before Docker, credentials or output writes."""

import os
import subprocess
import sys

import pytest

from scripts.verify_minio_publication import validate_selection


@pytest.mark.skipif(sys.platform != "linux", reason="Linux numerical acceptance only")
@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars"])
@pytest.mark.parametrize("window", ["reply", "preparation", "exit", "three_generations"])
def test_saved_gnn_selects_explicit_four_variants_and_four_windows(variant, window):
    assert validate_selection("GNNTopologyModel", None, True, window == "preparation",
                              service_exit=window in {"exit", "three_generations"},
                              publication_generations=3 if window == "three_generations" else 2,
                              graph_variant=variant, graph_saved_gnn=True) == "GNNTopologyModel"


@pytest.mark.parametrize("changes", [
    {"component": None}, {"component": "FieldSurrogate"}, {"execution_shape": "cnn_temporal_v1"},
    {"run_minimal_cpu": False}, {"graph_variant": None}, {"graph_variant": "derived_pod"},
    {"cnn_variant": "custom2d"}, {"cnn_saved_lstm": True},
    {"preparation_failure": True, "service_exit": True}, {"publication_generations": 3},
    {"graph_saved_gnn": "true"}, {"graph_saved_gnn": 1}, {"graph_saved_gnn": None},
])
def test_saved_gnn_refuses_ambiguous_scope_before_effects(changes):
    arguments = dict(component="GNNTopologyModel", execution_shape=None, run_minimal_cpu=True,
                     preparation_failure=False, graph_variant="sage-no-pinn", graph_saved_gnn=True)
    arguments.update(changes)
    with pytest.raises(ValueError):
        validate_selection(**arguments)


@pytest.mark.parametrize("options", [[], ["--component", "GNNTopologyModel", "--run-minimal-cpu"]])
def test_saved_gnn_cli_requires_explicit_variant_before_external_access(tmp_path, options):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent"), "--output", str(output),
        "--prefix", "acceptance/output-unused-saved-gnn/", "--expected-image", "not-an-image",
        "--graph-saved-gnn", *options], env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "graph-saved-gnn requires explicit GNN variant CPU acceptance" in result.stderr
    assert not output.exists()


def test_saved_gnn_help_distinguishes_v7_from_preset_v2():
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication", "--help"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stderr
    assert "--graph-saved-gnn" in result.stdout and "Separate v7 saved GNN" in result.stdout
    assert "Existing preset v2" in result.stdout
