"""Explicit owned service-exit acceptance selection, before any external access."""
import sys

import pytest


@pytest.mark.parametrize("options,message", [
    ({"run_minimal_cpu": False}, "service-exit requires --run-minimal-cpu"),
    ({"preparation_failure": True}, "service-exit and preparation-failure are mutually exclusive"),
    ({"component": "LSTMBlackbox"}, "service-exit currently qualifies fixed/explicit field or preset temporal only"),
    ({"component": None, "execution_shape": "custom_cnn_temporal"}, "service-exit currently qualifies fixed/explicit field or preset temporal only"),
    ({}, "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"),
])
def test_service_exit_selection_refuses_unsafe_scope_before_external_access(tmp_path, options, message):
    from scripts.verify_minio_publication import verify

    arguments = dict(component="FieldSurrogate", run_minimal_cpu=True, service_exit=True)
    arguments.update(options)
    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", **arguments)
    assert not output.exists()


def test_explicit_field_service_exit_reaches_linux_and_prefix_guard(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", component="GNNTopologyModel",
               run_minimal_cpu=True, service_exit=True)
    assert not output.exists()


def test_samegrid_service_exit_reaches_linux_and_prefix_guard(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", execution_shape="same_grid_temporal_v1",
               run_minimal_cpu=True, service_exit=True)
    assert not output.exists()


def test_cnn_service_exit_reaches_linux_and_prefix_guard(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "absent", output=output, prefix="not-allowed",
               expected_image="not-an-image", execution_shape="cnn_temporal_v1",
               run_minimal_cpu=True, service_exit=True)
    assert not output.exists()
