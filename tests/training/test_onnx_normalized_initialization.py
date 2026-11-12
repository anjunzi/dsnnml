"""Fixed source statistics survive disposable probes and internal packages."""

import hashlib
import io
import json
import zipfile

import numpy as np
import onnx  # noqa: F401 -- Windows native import ordering
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_initialization import build_initialization, load_initialization
from dsnnml.training.onnx_training_probe import run_training_probe
from tests.training.test_onnx_cnn_normalization import normalized_source
from tests.training.test_onnx_training_probe import dataset


def known_source(tmp_path):
    def zero_weights(model):
        with torch.no_grad():
            for value in model.parameters():
                value.zero_()

    parameters, _, raw = normalized_source(tmp_path, initialize=zero_weights)
    arrays = {}
    for split in ("train", "validation", "test"):
        arrays[split + "_grids"] = np.zeros((2, 2, 4, 4), dtype=np.float32)
        arrays[split + "_targets"] = np.array([[12., -19.5], [12., -19.5]], dtype=np.float32)
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **arrays)
    ref = ArtifactRef.from_local_file("normalized-probe", path, kind="dataset", format="npz",
        metadata={"contract_id": "grid-supervised-v1", "input_variables": parameters["input_variables"],
                  "target_variables": parameters["output_variables"]})
    return parameters, raw, path.read_bytes(), {"training_data": ref.to_dict(), "split": "train"}


def test_probe_uses_fixed_source_statistics_and_discards_its_update(tmp_path):
    parameters, raw, data, request = known_source(tmp_path)
    rng = torch.get_rng_state().clone()
    mapping, equivalence, probe = run_training_probe(raw, parameters, data, request, tmp_path,
                                                     normalization_wrapper=True)
    # Zero regressor, physical prediction [10,-20], target [12,-19.5]:
    # fixed scales [2,.25] give normalized residuals [1,2], mean square 2.5.
    assert probe["loss_before_train_mode"] == 2.5
    assert probe["normalization"] == "fixed_source_constants"
    assert probe["loss"] == "source_normalized_output_mse"
    assert probe["normalization_sha256"]
    assert probe["contract"] == "onnx-cnn-normalized-training-probe-v1"
    assert probe["steps"] == 1 and probe["probe_updates_discarded"]
    assert probe["initial_state_sha256"] == probe["restored_initial_state_sha256"] == mapping["mapped_state_sha256"]
    assert probe["probe_updated_state_sha256"] != probe["initial_state_sha256"]
    assert probe["equivalence_sha256"] == equivalence["equivalence_sha256"]
    assert torch.equal(rng, torch.get_rng_state())
    assert (tmp_path / "normalized.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data


def test_package_preserves_original_weights_and_exact_source_statistics(tmp_path):
    parameters, raw, data, request = known_source(tmp_path)
    package, manifest = build_initialization(raw, parameters, data, request, tmp_path, normalization_wrapper=True)
    loaded, state = load_initialization(package, hashlib.sha256(package).hexdigest(), parameters,
                                        normalization_wrapper=True)
    assert loaded == manifest and manifest["contract"] == "onnx-cnn-normalized-initialization-v1"
    assert manifest["normalization"] == "fixed_source_constants"
    assert manifest["normalization_parameters"]["input_mean"] == [2., -3.]
    assert manifest["normalization_parameters"]["output_scale"] == [2., .25]
    assert manifest["loss"] == "source_normalized_output_mse"
    assert mapped_state_digest(state) == manifest["initial_state_sha256"]
    assert all(torch.count_nonzero(value) == 0 for value in state.values())
    assert not manifest["training_ready"] and not manifest["resume_supported"]
    with pytest.raises(OnnxImportError):
        load_initialization(package, hashlib.sha256(package).hexdigest(), parameters)


def test_isolated_probe_publishes_only_explicit_fixed_statistics_package(tmp_path):
    parameters, raw, data, request = known_source(tmp_path)
    output = tmp_path / "initialization.zip"
    report = inspect_local_onnx(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, verify_equivalence=True, training_probe=request, initialization_output=output,
        normalization_wrapper=True)
    assert report["normalization_request_sha256"]
    assert report["training_probe"]["loss_before_train_mode"] == 2.5
    manifest, state = load_initialization(output.read_bytes(), report["initialization"]["sha256"], parameters,
                                         normalization_wrapper=True)
    assert manifest["normalization_sha256"] == report["training_probe"]["normalization_sha256"]
    assert manifest["initial_state_sha256"] != report["training_probe"]["probe_updated_state_sha256"]
    assert all(torch.count_nonzero(value) == 0 for value in state.values())
    assert (tmp_path / "normalized.onnx").read_bytes() == raw and (tmp_path / "data.npz").read_bytes() == data
    assert not list(tmp_path.glob(".onnx-init-*"))


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_normalized_probe_and_package_cover_all_controlled_dimensions(tmp_path, dimension, batch_norm):
    parameters, original, raw = normalized_source(tmp_path, dimension, batch_norm)
    data, request = dataset(tmp_path, parameters)
    package, manifest = build_initialization(raw, parameters, data, request, tmp_path, normalization_wrapper=True)
    _, state = load_initialization(package, hashlib.sha256(package).hexdigest(), parameters, normalization_wrapper=True)
    assert all(torch.equal(value, original.regressor.state_dict()[key]) for key, value in state.items())
    assert manifest["normalization_parameters"]["input_scale"] == [.5, 4.]
    assert manifest["normalization_parameters"]["output_mean"] == [10., -20.]


@pytest.fixture(scope="module")
def normalized_package(tmp_path_factory):
    directory = tmp_path_factory.mktemp("normalized-package")
    parameters, raw, data, request = known_source(directory)
    package, _ = build_initialization(raw, parameters, data, request, directory, normalization_wrapper=True)
    return parameters, package


@pytest.mark.parametrize("fault", ["statistics", "statistics_digest", "loss", "probe_statistics",
    "probe_loss", "probe_mapping", "equivalence_mapping", "equivalence_status", "weights", "source", "contract"])
def test_rehashed_package_cannot_hide_inconsistent_statistics_or_evidence(normalized_package, fault):
    from onnx import numpy_helper

    parameters, package = normalized_package
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries.pop("manifest.json"))
    evidence = json.loads(entries["evidence.json"])
    if fault == "statistics":
        manifest["normalization_parameters"]["output_scale"][0] = 3.
    elif fault == "statistics_digest":
        manifest["normalization_sha256"] = "0" * 64
    elif fault == "loss":
        manifest["loss"] = "raw_output_mse"
    elif fault == "probe_statistics":
        evidence["probe"]["normalization_sha256"] = "0" * 64
    elif fault == "probe_loss":
        evidence["probe"]["loss"] = "raw_output_mse"
    elif fault == "probe_mapping":
        evidence["probe"]["mapping_sha256"] = "0" * 64
    elif fault == "equivalence_mapping":
        evidence["equivalence"]["mapping_sha256"] = "0" * 64
    elif fault == "equivalence_status":
        evidence["equivalence"]["initial_equivalence_status"] = "failed"
    elif fault == "weights":
        key = next(name for name in entries if name.startswith("weights/"))
        entries[key] = bytes([entries[key][0] ^ 1]) + entries[key][1:]
    elif fault == "source":
        proto = onnx.load_model_from_string(entries["source.onnx"])
        tensor = next(t for t in proto.graph.initializer if t.name == "output_scale")
        tensor.CopyFrom(numpy_helper.from_array(np.array([3., .25], dtype=np.float32), tensor.name))
        entries["source.onnx"] = proto.SerializeToString()
    else:
        manifest["contract"] = "onnx-cnn-initialization-v1"
    entries["evidence.json"] = json.dumps(evidence).encode()
    # Rehash all transport metadata so rejection must include semantic checks.
    manifest["entries"] = {name: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                           for name, value in entries.items()}
    entries["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    changed = output.getvalue()
    with pytest.raises(OnnxImportError):
        load_initialization(changed, hashlib.sha256(changed).hexdigest(), parameters, normalization_wrapper=True)


@pytest.mark.parametrize("fault", ["request", "mapping", "loss", "statistics", "package"])
def test_worker_response_cannot_change_the_explicit_normalization_contract(tmp_path, monkeypatch, fault):
    from dsnnml.service import onnx_import_preview

    parameters, raw, _, request = known_source(tmp_path)
    actual_run = onnx_import_preview.subprocess.run
    def change_response(command, *args, **kwargs):
        from pathlib import Path

        result = actual_run(command, *args, **kwargs)
        path = Path(command[4])
        response = json.loads(path.read_bytes())
        assert response["ok"] is True
        report = response["report"]
        if fault == "request":
            report["normalization_request_sha256"] = "0" * 64
        elif fault == "mapping":
            report["mapping"]["contract"] = "onnx-controlled-cnn-v1"
        elif fault == "loss":
            report["training_probe"]["loss"] = "raw_output_mse"
        elif fault == "statistics":
            report["training_probe"]["normalization_sha256"] = "0" * 64
        else:
            report["initialization"]["normalization_sha256"] = "0" * 64
        path.write_text(json.dumps(response), encoding="utf-8")
        return result
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change_response)
    output = tmp_path / "must-not-publish.zip"
    with pytest.raises(OnnxImportError):
        inspect_local_onnx(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(), target=parameters,
            verify_equivalence=True, training_probe=request, initialization_output=output, normalization_wrapper=True)
    assert not output.exists() and not list(tmp_path.glob(".onnx-init-*"))
    assert (tmp_path / "normalized.onnx").read_bytes() == raw


@pytest.mark.parametrize("mode", ["mapping", "equivalence", "probe"])
def test_isolated_modes_preserve_the_explicit_wrapper_selection(tmp_path, mode):
    parameters, raw, _, request = known_source(tmp_path)
    report = inspect_local_onnx(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, verify_equivalence=mode != "mapping",
        training_probe=request if mode == "probe" else None, normalization_wrapper=True)
    assert report["normalization_request_sha256"] and not report["training_ready"]
    assert report["mapping"]["contract"] == "onnx-controlled-cnn-normalized-v1"
    assert ("equivalence" in report) == (mode != "mapping")
    assert ("training_probe" in report) == (mode == "probe")
    assert "initialization" not in report and not list(tmp_path.glob("*.zip"))


def test_fixed_statistics_do_not_fit_test_labels_or_change_probe_update(tmp_path):
    parameters, _, raw = normalized_source(tmp_path, batch_norm=True)
    data, request = dataset(tmp_path, parameters)
    _, _, first = run_training_probe(raw, parameters, data, request, tmp_path, normalization_wrapper=True)
    data, request = dataset(tmp_path, parameters, test_shift=10000.)
    _, _, second = run_training_probe(raw, parameters, data, request, tmp_path, normalization_wrapper=True)
    assert first["dataset_sha256"] != second["dataset_sha256"]
    for key in ("normalization_sha256", "probe_updated_state_sha256", "loss_before_train_mode", "loss_after_eval_mode"):
        assert first[key] == second[key]


def test_tiny_source_scale_cannot_hide_nonfinite_transformed_labels(tmp_path):
    from onnx import numpy_helper

    parameters, raw, data, request = known_source(tmp_path)
    proto = onnx.load_model_from_string(raw)
    tensor = next(t for t in proto.graph.initializer if t.name == "output_scale")
    tensor.CopyFrom(numpy_helper.from_array(np.array([1e-40, .25], dtype=np.float32), tensor.name))
    with pytest.raises(OnnxImportError) as failure:
        run_training_probe(proto.SerializeToString(), parameters, data, request, tmp_path, normalization_wrapper=True)
    assert failure.value.code == "ONNX_PROBE_NONFINITE"


def test_normalized_publication_never_overwrites_an_existing_artifact(tmp_path):
    parameters, raw, _, request = known_source(tmp_path)
    output = tmp_path / "keep.zip"
    output.write_bytes(b"existing evidence")
    with pytest.raises(OnnxImportError):
        inspect_local_onnx(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(), target=parameters,
            verify_equivalence=True, training_probe=request, initialization_output=output, normalization_wrapper=True)
    assert output.read_bytes() == b"existing evidence"
    assert not list(tmp_path.glob(".onnx-init-*"))
