"""Actual isolated mapping; no inference session or training."""

import hashlib

import onnx  # noqa: F401 -- native import order
import pytest

from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_cnn_mapping import export, target


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_isolated_mapping_binds_requested_target_and_preserves_file(tmp_path, dimension):
    parameters = target(dimension, True)
    _, raw = export(tmp_path, parameters)
    path = tmp_path / "input.onnx"
    report = inspect_local_onnx(path, hashlib.sha256(raw).hexdigest(), target=parameters)
    assert report["mapping"]["mapping_status"] == "verified"
    assert report["mapping"]["target"] == parameters
    assert report["training_ready"] is report["mapping"]["training_ready"] is False
    assert "initial_equivalence" in report["pending_checks"]
    assert path.read_bytes() == raw


def test_isolated_mapping_rejects_wrong_target(tmp_path):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    parameters["grid_width"] = 5
    with pytest.raises(OnnxImportError) as error:
        inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(), target=parameters)
    assert error.value.code == "ONNX_CNN_MAPPING_UNSUPPORTED"
