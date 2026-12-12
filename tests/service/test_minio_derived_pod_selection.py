"""Explicit v8 selection must not promote old presets or touch external state."""

import os
import subprocess
import sys

import pytest

from scripts.verify_minio_publication import validate_selection


@pytest.mark.skipif(sys.platform != "linux", reason="Linux numerical acceptance only")
@pytest.mark.parametrize("variant", ["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars", "sage-automatic"])
@pytest.mark.parametrize("window", ["reply", "preparation", "exit", "three_generations"])
def test_derived_pod_selects_explicit_five_recipes_and_four_windows(variant, window):
    assert validate_selection("GNNTopologyModel", None, True, window == "preparation",
        service_exit=window in {"exit", "three_generations"},
        publication_generations=3 if window == "three_generations" else 2,
        graph_variant=variant, graph_derived_pod=True) == "GNNTopologyModel"


@pytest.mark.parametrize("changes", [
    {"component": None}, {"component": "FieldSurrogate"}, {"execution_shape": "cnn_temporal_v1"},
    {"run_minimal_cpu": False}, {"graph_variant": None}, {"graph_variant": "unknown"},
    {"cnn_variant": "custom2d"}, {"cnn_saved_lstm": True}, {"graph_saved_gnn": True},
    {"preparation_failure": True, "service_exit": True}, {"publication_generations": 3},
    {"graph_derived_pod": "true"}, {"graph_derived_pod": 1}, {"graph_derived_pod": None},
])
def test_derived_pod_rejects_ambiguous_selection(changes):
    arguments = dict(component="GNNTopologyModel", execution_shape=None, run_minimal_cpu=True,
        preparation_failure=False, graph_variant="sage-no-pinn", graph_derived_pod=True)
    arguments.update(changes)
    with pytest.raises(ValueError):
        validate_selection(**arguments)


@pytest.mark.parametrize("saved", [False, True])
def test_automatic_rank_does_not_expand_v2_or_v7(saved):
    with pytest.raises(ValueError):
        validate_selection("GNNTopologyModel", None, True, False,
                           graph_variant="sage-automatic", graph_saved_gnn=saved)


def test_derived_pod_cli_requires_explicit_recipe_before_external_access(tmp_path):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent"), "--output", str(output),
        "--prefix", "acceptance/output-unused-derived-pod/", "--expected-image", "not-an-image",
        "--graph-derived-pod", "--component", "GNNTopologyModel", "--run-minimal-cpu"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "graph-derived-pod requires explicit GNN variant CPU acceptance" in result.stderr
    assert not output.exists()
