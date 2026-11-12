"""Process-only ONNX inspection; no runtime session, model fit or Run creation."""

import hashlib
import subprocess

import pytest

from dsnnml.service import onnx_import_preview
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_import import model


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.onnx"
    raw = model().SerializeToString()
    path.write_bytes(raw)
    return path, raw, hashlib.sha256(raw).hexdigest()


def test_real_isolated_parser_preserves_source_and_has_no_training_permit(source):
    path, raw, digest = source
    result = onnx_import_preview.inspect_local_onnx(path, digest)
    assert result["source_sha256"] == digest and result["training_ready"] is False
    assert result["parser_identity"]["onnx"]
    assert path.read_bytes() == raw


def test_real_worker_returns_rejection_without_raw_exception_or_path(tmp_path):
    path = tmp_path / "private-name.onnx"
    raw = b"invalid proto"
    path.write_bytes(raw)
    with pytest.raises(OnnxImportError) as error:
        onnx_import_preview.inspect_local_onnx(path, hashlib.sha256(raw).hexdigest())
    assert error.value.code == "ONNX_PARSE_INVALID" and str(path) not in str(error.value)


@pytest.mark.parametrize("fault,code", [("digest", "ONNX_SOURCE_CHANGED"),
    ("format", "ONNX_CHECKSUM_REQUIRED"), ("busy", "ONNX_PREVIEW_BUSY"),
    ("timeout", "ONNX_PARSER_TIMEOUT"), ("failure", "ONNX_PARSER_FAILED")])
def test_admission_failures_do_not_change_source(source, monkeypatch, fault, code):
    path, raw, digest = source
    if fault == "digest":
        digest = "0" * 64
    elif fault == "format":
        digest = "not-a-hash"
    elif fault == "busy":
        assert onnx_import_preview._SLOT.acquire(blocking=False)
    else:
        def fail(*args, **kwargs):
            if fault == "timeout":
                raise subprocess.TimeoutExpired("test", 20)
            return subprocess.CompletedProcess([], 1)
        monkeypatch.setattr(onnx_import_preview.subprocess, "run", fail)
    try:
        with pytest.raises(OnnxImportError) as error:
            onnx_import_preview.inspect_local_onnx(path, digest)
        assert error.value.code == code
    finally:
        if fault == "busy":
            onnx_import_preview._SLOT.release()
    assert path.read_bytes() == raw


def test_source_changed_after_worker_is_not_accepted(source, monkeypatch):
    path, raw, digest = source
    original = onnx_import_preview.subprocess.run
    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        path.write_bytes(raw + b"changed")
        return result
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change)
    with pytest.raises(OnnxImportError) as error:
        onnx_import_preview.inspect_local_onnx(path, digest)
    assert error.value.code == "ONNX_SOURCE_CHANGED"
