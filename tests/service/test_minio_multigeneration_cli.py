"""Bounded three-generation qualification, before credentials or task creation."""
import sys

import pytest


@pytest.mark.parametrize("variant", ["gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"])
def test_preset_graph_three_generation_keeps_linux_and_prefix_guards(tmp_path, variant):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", component="GNNTopologyModel", graph_variant=variant,
               run_minimal_cpu=True, service_exit=True, publication_generations=3)
    assert not output.exists()


@pytest.mark.parametrize("options,message", [
    ({"publication_generations": 1}, "publication-generations must be 2 or 3"),
    ({"publication_generations": True}, "publication-generations must be 2 or 3"),
    ({"publication_generations": 4}, "publication-generations must be 2 or 3"),
    ({"service_exit": False}, "three publication generations require --service-exit"),
    ({"component": "LSTMBlackbox"}, "three-generation acceptance requires a qualified field or temporal target"),
    ({"component": None, "execution_shape": "unqualified_temporal"}, "three-generation acceptance requires a qualified field or temporal target"),
    ({}, "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"),
])
def test_three_generation_selection_is_bounded_before_external_access(tmp_path, options, message):
    from scripts.verify_minio_publication import verify

    arguments = dict(component="FieldSurrogate", run_minimal_cpu=True, service_exit=True, publication_generations=3)
    arguments.update(options)
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", **arguments)
    assert not output.exists()


@pytest.mark.parametrize("target", [
    {"component": "GNNTopologyModel"},
    {"execution_shape": "same_grid_temporal_v1"},
    {"execution_shape": "cnn_temporal_v1"},
])
def test_other_qualified_compositions_reach_three_generation_linux_prefix_guard(tmp_path, target):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", run_minimal_cpu=True, service_exit=True,
               publication_generations=3, **target)
    assert not output.exists()
