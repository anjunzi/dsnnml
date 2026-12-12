"""Explicit acceptance scope is resolved before accessing Docker or secrets."""

import sys

import pytest

from scripts.verify_minio_publication import validate_selection


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only numerical acceptance entry")
@pytest.mark.parametrize("variant", ["custom1d", "custom2d", "custom3d"])
@pytest.mark.parametrize("window", ["reply", "preparation", "exit", "three_generations"])
def test_explicit_custom_cnn_acceptance_scope(variant, window):
    assert validate_selection(None, "cnn_temporal_v1", True, window == "preparation",
                              service_exit=window in {"exit", "three_generations"},
                              publication_generations=3 if window == "three_generations" else 2,
                              cnn_variant=variant) is None


@pytest.mark.parametrize("changes", [
    {"cnn_variant": "preset"}, {"component": "LSTMBlackbox"},
    {"execution_shape": "same_grid_temporal_v1"}, {"run_minimal_cpu": False},
    {"preparation_failure": True, "service_exit": True},
    {"preparation_failure": True, "publication_generations": 3},
    {"graph_variant": "gat-no-pinn"}, {"publication_generations": 3},
])
def test_custom_cnn_does_not_silently_select_other_acceptance(changes):
    arguments = dict(component=None, execution_shape="cnn_temporal_v1", run_minimal_cpu=True,
                     preparation_failure=False, cnn_variant="custom2d")
    arguments.update(changes)
    with pytest.raises(ValueError):
        validate_selection(**arguments)
