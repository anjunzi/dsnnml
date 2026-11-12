"""Bounded flat probe/publication preserves source, layout and original state."""

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import pytest
import torch

from dsnnml.service import onnx_import_preview
from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_cnn_mapping import _digest
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_initialization import load_initialization
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_training_probe import dataset


def test_flat_probe_runs_in_bounded_worker_without_publishing(tmp_path):
    target, _, raw = flattened_source(tmp_path)
    data, request = dataset(tmp_path, target)
    report = inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(),
        target=target, normalization_wrapper=True, flattened_input=True,
        verify_equivalence=True, training_probe=request)
    probe = report["training_probe"]
    assert probe["contract"] == "onnx-cnn-flat-normalized-training-probe-v1"
    assert probe["input_layout"] == report["mapping"]["input_layout"]
    assert probe["input_layout_sha256"] == report["input_layout_sha256"]
    assert probe["probe_updates_discarded"] and not probe["training_ready"]
    assert probe["restored_initial_state_sha256"] == report["mapping"]["mapped_state_sha256"]
    assert probe["probe_updated_state_sha256"] != probe["restored_initial_state_sha256"]
    assert "initialization" not in report and not list(tmp_path.glob("*.zip"))
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_flat_initialization_publishes_original_state_after_bounded_probe(tmp_path, dimension, batch_norm):
    target, original, raw = flattened_source(tmp_path, dimension, batch_norm)
    data, request = dataset(tmp_path, target)
    output = tmp_path / "initialization.zip"
    report = inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(),
        target=target, normalization_wrapper=True, flattened_input=True,
        verify_equivalence=True, training_probe=request, initialization_output=output)
    identity = report["initialization"]
    manifest, state = load_initialization(output.read_bytes(), identity["sha256"], target,
        normalization_wrapper=True, flattened_input=True)
    assert identity["contract"] == "onnx-cnn-flat-normalized-initialization-v1"
    assert identity["input_layout_sha256"] == manifest["input_layout_sha256"] == report["input_layout_sha256"]
    assert manifest["initial_state_sha256"] != report["training_probe"]["probe_updated_state_sha256"]
    assert all(torch.equal(value, original.regressor.state_dict()[key]) for key, value in state.items())
    assert not report["training_ready"] and not identity["training_ready"] and not identity["resume_supported"]
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data
    assert not list(tmp_path.glob(".onnx-init-*"))


@pytest.mark.parametrize("fault", ["layout", "layout_type", "statistics", "loss", "source", "target", "evidence",
                                  "weights", "extra", "compression"])
def test_parent_rejects_rehashed_flat_package_layout_before_publication(tmp_path, monkeypatch, fault):
    target, _, raw = flattened_source(tmp_path)
    _, request = dataset(tmp_path, target)
    actual_run = onnx_import_preview.subprocess.run

    def changed_package(command, *args, **kwargs):
        result = actual_run(command, *args, **kwargs)
        report_path = Path(command[4])
        response = json.loads(report_path.read_bytes())
        assert response["ok"]
        package_path = report_path.parent / "initialization.zip"
        with zipfile.ZipFile(package_path) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        manifest = json.loads(entries["manifest.json"])
        if fault in {"layout", "layout_type"}:
            manifest["input_layout"]["grid_shape"] = [2., 4., 4.] if fault == "layout_type" else [2, 2, 8]
        elif fault == "statistics":
            manifest["normalization_parameters"]["input_scale"][0] = 3.
        elif fault == "loss":
            manifest["loss"] = "raw_output_mse"
        elif fault == "source":
            entries["source.onnx"] += b"changed"
        elif fault == "target":
            changed_target = json.loads(entries["target.json"])
            changed_target["output_variables"] = list(reversed(changed_target["output_variables"]))
            entries["target.json"] = json.dumps(changed_target).encode()
        elif fault == "evidence":
            evidence = json.loads(entries["evidence.json"])
            evidence["probe"]["dataset_sha256"] = "0" * 64
            entries["evidence.json"] = json.dumps(evidence).encode()
        elif fault == "weights":
            name = next(name for name in entries if name.startswith("weights/"))
            entries[name] = bytes([entries[name][0] ^ 1]) + entries[name][1:]
        manifest["entries"] = {name: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                               for name, value in entries.items() if name != "manifest.json"}
        entries["manifest.json"] = json.dumps(manifest).encode()
        if fault == "extra":
            entries["extra.bin"] = b"unexpected"
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED if fault == "compression" else zipfile.ZIP_STORED) as archive:
            for name, value in entries.items():
                archive.writestr(name, value)
        changed = output.getvalue()
        package_path.write_bytes(changed)
        response["report"]["initialization"].update(sha256=hashlib.sha256(changed).hexdigest(), size_bytes=len(changed))
        # Semantics still need checking if transport digests are refreshed.
        # For raw weights, retain the worker's pinned manifest identity: parent
        # does not rerun native model mapping; worker already verified the bytes.
        if fault != "weights":
            response["report"]["initialization"]["manifest_sha256"] = _digest(manifest)
        report_path.write_text(json.dumps(response), encoding="utf-8")
        return result

    monkeypatch.setattr(onnx_import_preview.subprocess, "run", changed_package)
    output = tmp_path / "must-not-publish.zip"
    with pytest.raises(OnnxImportError):
        inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(), target=target,
            normalization_wrapper=True, flattened_input=True, verify_equivalence=True,
            training_probe=request, initialization_output=output)
    assert not output.exists() and not list(tmp_path.glob(".onnx-init-*"))


@pytest.mark.parametrize("fault", ["layout", "layout_type", "layout_digest", "contract", "statistics", "loss",
    "request", "data", "discarded", "steps_type", "batch", "rows", "missing_probe", "extra_initialization"])
def test_flat_probe_rejects_report_mismatch(tmp_path, monkeypatch, fault):
    target, _, raw = flattened_source(tmp_path)
    data, request = dataset(tmp_path, target)
    actual_run = onnx_import_preview.subprocess.run

    def change_report(command, *args, **kwargs):
        completed = actual_run(command, *args, **kwargs)
        path = Path(command[4])
        response = json.loads(path.read_bytes())
        assert response["ok"]
        report = response["report"]
        probe = report["training_probe"]
        if fault in {"layout", "layout_type"}:
            probe["input_layout"]["grid_shape"] = [2., 4., 4.] if fault == "layout_type" else [2, 2, 8]
        elif fault == "missing_probe":
            del report["training_probe"]
        elif fault == "extra_initialization":
            report["initialization"] = {}
        else:
            key, value = {"layout_digest": ("input_layout_sha256", "0" * 64),
                "contract": ("contract", "onnx-cnn-normalized-training-probe-v1"),
                "statistics": ("normalization_sha256", "0" * 64), "loss": ("loss", "raw_output_mse"),
                "request": ("probe_request_sha256", "0" * 64), "data": ("dataset_sha256", "0" * 64),
                "discarded": ("probe_updates_discarded", False), "steps_type": ("steps", True),
                "batch": ("batch_size", 3), "rows": ("row_indices", [1, 0])}[fault]
            probe[key] = value
        path.write_text(json.dumps(response), encoding="utf-8")
        return completed

    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change_report)
    with pytest.raises(OnnxImportError):
        inspect_local_onnx(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(), target=target,
            normalization_wrapper=True, flattened_input=True, verify_equivalence=True, training_probe=request)
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data
    assert not list(tmp_path.glob("*.zip"))


@pytest.mark.parametrize("fault", ["source_after_worker", "data_after_worker", "source_before_link", "data_before_link",
                                  "timeout", "worker_exit", "existing_destination"])
def test_failed_flat_publication_keeps_sources_and_existing_artifacts(tmp_path, monkeypatch, fault):
    target, _, raw = flattened_source(tmp_path)
    data, request = dataset(tmp_path, target)
    source, data_path = tmp_path / "flattened.onnx", tmp_path / "data.npz"
    output = tmp_path / "initialization.zip"
    if fault == "existing_destination":
        output.write_bytes(b"previous artifact")
    actual_run = onnx_import_preview.subprocess.run
    actual_fsync = onnx_import_preview.os.fsync
    directories = []

    def change_after_worker(command, *args, **kwargs):
        directories.append(Path(command[4]).parent)
        assert kwargs["timeout"] == 20
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, 20)
        if fault == "worker_exit":
            return subprocess.CompletedProcess(command, 1)
        completed = actual_run(command, *args, **kwargs)
        if fault in {"source_after_worker", "data_after_worker"}:
            (source if fault.startswith("source") else data_path).write_bytes(b"changed fixture")
        return completed

    def change_before_link(fd):
        actual_fsync(fd)
        if fault in {"source_before_link", "data_before_link"}:
            (source if fault.startswith("source") else data_path).write_bytes(b"changed fixture")

    with monkeypatch.context() as patch:
        patch.setattr(onnx_import_preview.subprocess, "run", change_after_worker)
        patch.setattr(onnx_import_preview.os, "fsync", change_before_link)
        with pytest.raises(OnnxImportError):
            inspect_local_onnx(source, hashlib.sha256(raw).hexdigest(), target=target,
                normalization_wrapper=True, flattened_input=True, verify_equivalence=True,
                training_probe=request, initialization_output=output)
    if fault == "existing_destination":
        assert output.read_bytes() == b"previous artifact"
    else:
        assert not output.exists()
    assert not list(tmp_path.glob(".onnx-init-*")) and all(not path.exists() for path in directories)
    if not fault.startswith("source_"):
        assert source.read_bytes() == raw
    if not fault.startswith("data_"):
        assert data_path.read_bytes() == data
    # A subsequent ordinary request proves the single slot was released.
    if fault in {"timeout", "worker_exit"}:
        report = inspect_local_onnx(source, hashlib.sha256(raw).hexdigest(), target=target,
                                   normalization_wrapper=True, flattened_input=True)
        assert report["mapping"]["mapping_status"] == "verified"
