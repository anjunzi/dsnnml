"""Flat layout selection through the real bounded import worker boundary."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import onnx  # noqa: F401 -- native import ordering on Windows
import pytest

from dsnnml.service import onnx_import_preview
from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_cnn_mapping import _digest
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_cnn_normalization import normalized_source


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("equivalence", [False, True], ids=["mapping", "equivalence"])
def test_isolated_flat_equivalence_preserves_source_and_layout_identity(tmp_path, dimension, equivalence):
    target, _, raw = flattened_source(tmp_path, dimension, batch_norm=True)
    result = inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(),
        target=target, normalization_wrapper=True, flattened_input=True, verify_equivalence=equivalence)
    assert result["mapping"]["contract"] == "onnx-controlled-cnn-flat-normalized-v1"
    if equivalence:
        assert result["equivalence"]["contract"] == "onnx-cnn-flat-normalized-initial-equivalence-v1"
        assert result["mapping"]["input_layout"] == result["equivalence"]["input_layout"]
    else:
        assert "equivalence" not in result
    assert result["layout_request_sha256"] and result["input_layout_sha256"]
    assert not result["training_ready"] and "training_probe" not in result and "initialization" not in result
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert not list(tmp_path.glob("*.zip")) and not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("fault", ["request", "layout_digest", "grid_rehashed", "source_kind_rehashed",
    "width_type_rehashed", "mapping_contract", "equivalence_contract", "equivalence_layout", "equivalence_layout_type"])
def test_parent_rejects_changed_worker_selection_or_layout(tmp_path, monkeypatch, fault):
    target, _, raw = flattened_source(tmp_path)
    original = onnx_import_preview.subprocess.run
    temporary = []

    def change(command, *args, **kwargs):
        completed = original(command, *args, **kwargs)
        path = Path(command[4])
        temporary.append(path.parent)
        response = json.loads(path.read_bytes())
        assert response["ok"] is True
        report = response["report"]
        layout = report["mapping"]["input_layout"]
        if fault == "request":
            report["layout_request_sha256"] = "0" * 64
        elif fault == "layout_digest":
            report["input_layout_sha256"] = "0" * 64
        elif fault == "mapping_contract":
            report["mapping"]["contract"] = "onnx-controlled-cnn-normalized-v1"
        elif fault == "equivalence_contract":
            report["equivalence"]["contract"] = "onnx-cnn-normalized-initial-equivalence-v1"
        elif fault == "equivalence_layout":
            report["equivalence"]["input_layout"]["shape_source"] = "different"
        elif fault == "equivalence_layout_type":
            report["equivalence"]["input_layout"]["grid_shape"] = [2.0, 4.0, 4.0]
        else:
            if fault == "grid_rehashed":
                layout["grid_shape"] = [2, 2, 8]
                layout["reshape_shape"] = [-1, 2, 2, 8]
            elif fault == "source_kind_rehashed":
                layout["shape_source_type"] = "dynamic_computation"
            else:
                layout["flat_width"] = 32.0
            report["input_layout_sha256"] = _digest(layout)
            report["equivalence"]["input_layout"] = layout
        path.write_text(json.dumps(response), encoding="utf-8")
        return completed

    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change)
    with pytest.raises(OnnxImportError) as failure:
        inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(), target=target,
            normalization_wrapper=True, flattened_input=True, verify_equivalence=True)
    assert failure.value.code == "ONNX_PARSER_FAILED"
    assert temporary and all(not path.exists() for path in temporary)
    assert (tmp_path / "flattened.onnx").read_bytes() == raw


@pytest.mark.parametrize("options", [{"flattened_input": None}, {"flattened_input": 1},
    {"flattened_input": "true"}, {"flattened_input": True},
    {"flattened_input": True, "normalization_wrapper": True},
    {"flattened_input": True, "normalization_wrapper": True, "target": {}, "training_probe": {}},
    {"flattened_input": True, "normalization_wrapper": True, "target": {}, "initialization_output": "unused.zip"}])
def test_unsupported_flat_selections_are_rejected_before_reading_files(tmp_path, options):
    with pytest.raises(OnnxImportError) as failure:
        inspect_local_onnx(tmp_path / "not-read.onnx", "0" * 64, **options)
    assert failure.value.code == "ONNX_CNN_TARGET_INVALID"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fault", ["changed_source", "timeout", "worker_exit"])
def test_flat_worker_failure_preserves_boundaries_and_releases_slot(tmp_path, monkeypatch, fault):
    target, _, raw = flattened_source(tmp_path)
    path = tmp_path / "flattened.onnx"
    digest = hashlib.sha256(raw).hexdigest()
    original = onnx_import_preview.subprocess.run
    temporary = []
    def change(command, *args, **kwargs):
        temporary.append(Path(command[3]).parent)
        assert kwargs["timeout"] == 20
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, 20)
        if fault == "worker_exit":
            return subprocess.CompletedProcess(command, 1)
        completed = original(command, *args, **kwargs)
        path.write_bytes(raw + b"changed")
        return completed
    with monkeypatch.context() as patch:
        patch.setattr(onnx_import_preview.subprocess, "run", change)
        with pytest.raises(OnnxImportError) as failure:
            inspect_local_onnx(path, digest, target=target, normalization_wrapper=True, flattened_input=True)
    assert failure.value.code == {"changed_source": "ONNX_SOURCE_CHANGED", "timeout": "ONNX_PARSER_TIMEOUT",
                                  "worker_exit": "ONNX_PARSER_FAILED"}[fault]
    assert all(not directory.exists() for directory in temporary)
    assert onnx_import_preview._SLOT.acquire(blocking=False)
    onnx_import_preview._SLOT.release()
    if fault != "changed_source":
        assert path.read_bytes() == raw
    assert not list(tmp_path.glob("*.zip"))


def test_grid_request_rejects_unsolicited_flat_metadata(tmp_path, monkeypatch):
    target, _, raw = normalized_source(tmp_path)
    original = onnx_import_preview.subprocess.run
    def change(command, *args, **kwargs):
        completed = original(command, *args, **kwargs)
        path = Path(command[4])
        response = json.loads(path.read_bytes())
        response["report"]["layout_request_sha256"] = "0" * 64
        path.write_text(json.dumps(response), encoding="utf-8")
        return completed
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change)
    with pytest.raises(OnnxImportError) as failure:
        inspect_local_onnx(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(),
                          target=target, normalization_wrapper=True)
    assert failure.value.code == "ONNX_PARSER_FAILED"


@pytest.mark.parametrize("unexpected", ["equivalence", "training_probe", "initialization"])
def test_flat_mapping_request_rejects_unrequested_worker_modes(tmp_path, monkeypatch, unexpected):
    target, _, raw = flattened_source(tmp_path)
    original = onnx_import_preview.subprocess.run
    def change(command, *args, **kwargs):
        completed = original(command, *args, **kwargs)
        path = Path(command[4])
        response = json.loads(path.read_bytes())
        assert response["ok"]
        response["report"][unexpected] = {"training_ready": False}
        path.write_text(json.dumps(response), encoding="utf-8")
        return completed
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change)
    with pytest.raises(OnnxImportError) as failure:
        inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(),
                          target=target, normalization_wrapper=True, flattened_input=True)
    assert failure.value.code == "ONNX_PARSER_FAILED"


@pytest.mark.parametrize("arguments", [["--flattened-input"], ["--normalization-wrapper", "--flattened-input"],
    ["target.json", "unapproved_mode", "probe.json", "data.npz", "--normalization-wrapper", "--flattened-input"]])
def test_worker_also_rejects_invalid_flat_modes_before_source_reading(tmp_path, arguments):
    output = tmp_path / "report.json"
    completed = subprocess.run([sys.executable, "-B", "-m", "dsnnml.service.onnx_import_preview",
        str(tmp_path / "missing.onnx"), str(output), *arguments], capture_output=True, timeout=20)
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    assert json.loads(output.read_bytes()) == {"ok": False, "code": "ONNX_PARSER_FAILED",
                                              "description_zh": "未知隔离预检参数。"}
