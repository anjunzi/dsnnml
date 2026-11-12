"""Original-weight package tests: one bounded CPU probe for the shared fixture."""

import hashlib
import io
import zipfile

import onnx  # noqa: F401 -- Windows native import order
import pytest

from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_initialization import build_initialization, load_initialization
from tests.training.test_onnx_cnn_mapping import export, target
from tests.training.test_onnx_training_probe import dataset


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    directory = tmp_path_factory.mktemp("onnx-initialization")
    parameters = target(batch_norm=True)
    _, raw = export(directory, parameters)
    data, request = dataset(directory, parameters)
    package, manifest = build_initialization(raw, parameters, data, request, directory)
    return package, manifest, parameters


def test_original_state_round_trip(artifact):
    package, manifest, parameters = artifact
    loaded, state = load_initialization(package, hashlib.sha256(package).hexdigest(), parameters)
    assert loaded == manifest
    assert mapped_state_digest(state) == manifest["initial_state_sha256"]
    assert not loaded["training_ready"] and not loaded["resume_supported"]
    assert all(int(value) == 0 for key, value in state.items() if key.endswith("num_batches_tracked"))


@pytest.mark.parametrize("fault", ["checksum", "weight", "extra", "target", "compressed"])
def test_tampered_or_wrong_identity_rejected(artifact, fault):
    package, _, parameters = artifact
    expected = hashlib.sha256(package).hexdigest()
    if fault == "checksum":
        expected = "0" * 64
    elif fault == "target":
        parameters = dict(parameters, input_variables=["wrong", "variables"])
    else:
        output = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(package)) as source, zipfile.ZipFile(output, "w",
                compression=zipfile.ZIP_DEFLATED if fault == "compressed" else zipfile.ZIP_STORED) as dest:
            for item in source.infolist():
                value = source.read(item.filename)
                if fault == "weight" and item.filename.startswith("weights/"):
                    value = bytes([value[0] ^ 1]) + value[1:]
                dest.writestr(item.filename, value)
            if fault == "extra":
                dest.writestr("../unexpected", b"no extraction allowed")
        package = output.getvalue()
        expected = hashlib.sha256(package).hexdigest()
    with pytest.raises(OnnxImportError):
        load_initialization(package, expected, parameters)


def test_isolated_publication(tmp_path):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    _, request = dataset(tmp_path, parameters)
    output = tmp_path / "initialization.zip"
    report = inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, verify_equivalence=True, training_probe=request, initialization_output=output)
    identity = report["initialization"]
    manifest, state = load_initialization(output.read_bytes(), identity["sha256"], parameters)
    assert mapped_state_digest(state) == manifest["initial_state_sha256"]
    assert manifest["initial_state_sha256"] != report["training_probe"]["probe_updated_state_sha256"]
    assert not list(tmp_path.glob(".onnx-init-*"))


def test_publication_does_not_overwrite(tmp_path):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    _, request = dataset(tmp_path, parameters)
    output = tmp_path / "existing.zip"
    output.write_bytes(b"keep")
    with pytest.raises(OnnxImportError):
        inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
            target=parameters, verify_equivalence=True, training_probe=request, initialization_output=output)
    assert output.read_bytes() == b"keep"
    assert not list(tmp_path.glob(".onnx-init-*"))


def test_changed_source_prevents_publication(tmp_path, monkeypatch):
    from dsnnml.service import onnx_import_preview

    parameters = target()
    _, raw = export(tmp_path, parameters)
    _, request = dataset(tmp_path, parameters)
    original_run = onnx_import_preview.subprocess.run
    def run(*args, **kwargs):
        result = original_run(*args, **kwargs)
        (tmp_path / "input.onnx").write_bytes(raw + b"changed")
        return result
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", run)
    output = tmp_path / "blocked.zip"
    with pytest.raises(OnnxImportError, match="身份发生变化"):
        inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
            target=parameters, verify_equivalence=True, training_probe=request, initialization_output=output)
    assert not output.exists() and not list(tmp_path.glob(".onnx-init-*"))
