"""A canceled or failed build must not publish or replace an FMU."""
from dsnnml.export.torchscript import torchscript_export

import numpy as np
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.fmu.packaging import available, build_verified_fmu

pytestmark = pytest.mark.skipif(not available(), reason="optional real FMU build tools")


def model(path):
    torchscript_export(torch.nn.Linear(2, 1).eval(), torch.zeros(1, 2), str(path),
                      input_names=["x"], output_names=["y"])


@pytest.mark.parametrize("point", ["fmu_before_build", "fmu_before_native_validation", "fmu_native_step", "fmu_before_publish"])
def test_cancel_preserves_previous_artifact_and_removes_temporary_files(tmp_path, point):
    source, target = tmp_path / "model.onnx", tmp_path / "model.fmu"
    model(source)
    target.write_bytes(b"previous-owned-artifact")
    token = CancellationToken()

    def check(current):
        if current == point:
            token.request("test cancellation")
        token.raise_if_requested(current)

    with pytest.raises(CancellationRequested):
        build_verified_fmu(source, target, check=check)
    assert target.read_bytes() == b"previous-owned-artifact"
    assert not list(tmp_path.glob("fmu-build-*"))


def test_native_parity_failure_does_not_publish(tmp_path, monkeypatch):
    source, target = tmp_path / "model.onnx", tmp_path / "model.fmu"
    model(source)

    def fail(*args, **kwargs):
        raise AssertionError("injected native parity failure")

    monkeypatch.setattr(np.testing, "assert_allclose", fail)
    with pytest.raises(AssertionError, match="injected"):
        build_verified_fmu(source, target)
    assert not target.exists()
    assert not list(tmp_path.glob("fmu-build-*"))


def test_instantiation_failure_unloads_library(tmp_path, monkeypatch):
    from fmpy.fmi2 import FMU2Slave

    source, target = tmp_path / "model.onnx", tmp_path / "model.fmu"
    model(source)

    def fail(self, *args, **kwargs):
        raise RuntimeError("injected instantiation failure")

    monkeypatch.setattr(FMU2Slave, "instantiate", fail)
    with pytest.raises(RuntimeError, match="injected instantiation"):
        build_verified_fmu(source, target)
    assert not target.exists()
    assert not list(tmp_path.glob("fmu-build-*"))


def test_repeated_identical_model_build_has_no_stale_module_path(tmp_path):
    source = tmp_path / "model.onnx"
    model(source)
    first = build_verified_fmu(source, tmp_path / "first.fmu")
    second = build_verified_fmu(source, tmp_path / "second.fmu")
    assert first["native_load_and_steps"] == second["native_load_and_steps"] == "passed"
    assert first["interface"]["model_sha256"] == second["interface"]["model_sha256"]
    assert not list(tmp_path.glob("fmu-build-*"))
