"""Field live acceptance is explicit and cannot silently train or change scope."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("variant", ["gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"])
def test_gat_variant_still_requires_explicit_cpu_before_storage_access(tmp_path, variant):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent"), "--output", str(output),
        "--prefix", "acceptance/output-unused-gat/", "--expected-image", "not-an-image",
        "--component", "GNNTopologyModel", "--graph-variant", variant],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
        text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "field component requires --run-minimal-cpu" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("options,message", [
    ({"component": "FieldSurrogate"}, "requires explicit GNNTopologyModel"),
    ({"component": None}, "requires explicit GNNTopologyModel"),
    ({"execution_shape": "same_grid_temporal_v1"}, "requires explicit GNNTopologyModel"),
    ({"graph_variant": "custom-gat"}, "unsupported graph acceptance variant"),
    ({"service_exit": True, "preparation_failure": True}, "mutually exclusive"),
    ({"publication_generations": 3}, "three publication generations require --service-exit"),
])
def test_graph_variant_refuses_unqualified_scope_before_storage_access(tmp_path, options, message):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    arguments = dict(component="GNNTopologyModel", graph_variant="gat-no-pinn", run_minimal_cpu=True)
    arguments.update(options)
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="acceptance/output-unused-gat/",
               expected_image="not-an-image", **arguments)
    assert not output.exists()


@pytest.mark.parametrize("variant", ["gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"])
def test_graph_service_exit_keeps_platform_and_prefix_guards(tmp_path, variant):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "service-exit CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="not-an-acceptance-prefix",
               expected_image="not-an-image", component="GNNTopologyModel", graph_variant=variant,
               run_minimal_cpu=True, service_exit=True)
    assert not output.exists()


@pytest.mark.parametrize("variant", ["gat-no-pinn", "gat-fixed-pinn", "sage-no-pinn", "sage-two-vars"])
def test_graph_preparation_keeps_platform_and_prefix_guards(tmp_path, variant):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    message = "new bounded synthetic output prefix" if sys.platform == "linux" else "field CPU acceptance requires Linux"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="not-an-acceptance-prefix",
               expected_image="not-an-image", component="GNNTopologyModel", graph_variant=variant,
               run_minimal_cpu=True, preparation_failure=True)
    assert not output.exists()


@pytest.mark.parametrize("component", ["FieldSurrogate", "GNNTopologyModel"])
def test_field_live_acceptance_requires_explicit_cpu_before_docker_or_storage(tmp_path, component):
    output = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent-config"), "--output", str(output),
        "--prefix", "acceptance/output-never-used/", "--expected-image", "not-an-image",
        "--component", component], env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 2
    assert "field component requires --run-minimal-cpu" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("component", ["UnqualifiedFieldModel"])
def test_unqualified_field_preparation_mode_refuses_before_any_side_effect(tmp_path, component):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="unsupported acceptance component"):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-never-used/", expected_image="not-an-image",
               component=component, run_minimal_cpu=True, preparation_failure=True)
    assert not output.exists()


@pytest.mark.parametrize("component", ["FieldSurrogate", "GNNTopologyModel"])
def test_field_preparation_selection_keeps_platform_and_prefix_guards(tmp_path, component):
    output = tmp_path / "never-created"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "missing"), "--output", str(output),
        "--prefix", "not-an-acceptance-prefix", "--expected-image", "not-an-image",
        "--component", component, "--run-minimal-cpu", "--preparation-failure"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
        text=True, encoding="utf-8", timeout=20)
    assert result.returncode == (1 if sys.platform == "linux" else 2)
    message = ("new bounded synthetic output prefix required" if sys.platform == "linux"
               else "field CPU acceptance requires Linux")
    assert message in result.stderr
    assert not output.exists()


@pytest.mark.skipif(sys.platform == "linux", reason="Windows guard; Linux is the qualified numerical host")
def test_field_cpu_acceptance_rejects_nonlinux_before_docker_or_credentials(tmp_path):
    from scripts.verify_minio_publication import verify

    output = tmp_path / "never-created"
    with pytest.raises(ValueError, match="field CPU acceptance requires Linux"):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-never-used/", expected_image="not-an-image",
               component="FieldSurrogate", run_minimal_cpu=True)
    assert not output.exists()
