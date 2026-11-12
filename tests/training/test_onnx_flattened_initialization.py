"""Flat source interfaces still train on grid data and preserve original state."""

import hashlib
import io
import json
import zipfile

import numpy as np
import onnx
import pytest
import torch
from onnx import helper, numpy_helper

from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_initialization import build_initialization, load_initialization
from dsnnml.training.onnx_training_probe import run_training_probe
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_normalized_initialization import known_source
from tests.training.test_onnx_training_probe import dataset


def test_flat_probe_uses_grid_data_and_discards_all_updates(tmp_path):
    parameters, _, raw = flattened_source(tmp_path)
    data, request = dataset(tmp_path, parameters)
    rng = torch.get_rng_state().clone()
    mapping, equivalence, probe = run_training_probe(raw, parameters, data, request, tmp_path,
        normalization_wrapper=True, flattened_input=True)
    assert probe["contract"] == "onnx-cnn-flat-normalized-training-probe-v1"
    assert probe["input_layout"] == mapping["input_layout"] == equivalence["input_layout"]
    assert len(probe["input_layout_sha256"]) == 64
    assert probe["steps"] == 1 and probe["batch_size"] == 2
    assert probe["split"] == "train" and probe["row_indices"] == [0, 1]
    assert probe["normalization"] == "fixed_source_constants"
    assert probe["loss"] == "source_normalized_output_mse"
    assert probe["restored_initial_state_sha256"] == mapping["mapped_state_sha256"]
    assert probe["probe_updated_state_sha256"] != probe["restored_initial_state_sha256"]
    assert probe["probe_updates_discarded"] and not probe["training_ready"]
    assert torch.equal(rng, torch.get_rng_state())
    assert (tmp_path / "flattened.onnx").read_bytes() == raw
    assert (tmp_path / "data.npz").read_bytes() == data


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_flat_package_requires_explicit_layout_and_contains_original_weights(tmp_path, dimension, batch_norm):
    parameters, original, raw = flattened_source(tmp_path, dimension, batch_norm)
    data, request = dataset(tmp_path, parameters)
    package, manifest = build_initialization(raw, parameters, data, request, tmp_path,
        normalization_wrapper=True, flattened_input=True)
    digest = hashlib.sha256(package).hexdigest()
    loaded, state = load_initialization(package, digest, parameters,
        normalization_wrapper=True, flattened_input=True)
    assert manifest == loaded and manifest["contract"] == "onnx-cnn-flat-normalized-initialization-v1"
    assert manifest["input_layout"]["grid_shape"] == [2] + [4] * dimension
    assert len(manifest["input_layout_sha256"]) == 64
    assert manifest["normalization_parameters"]["input_scale"] == [.5, 4.]
    assert manifest["loss"] == "source_normalized_output_mse"
    assert not manifest["training_ready"] and not manifest["resume_supported"]
    assert set(state) == set(original.regressor.state_dict())
    assert all(torch.equal(value, original.regressor.state_dict()[key]) for key, value in state.items())
    for options in ({}, {"normalization_wrapper": True}, {"flattened_input": True}):
        with pytest.raises(OnnxImportError):
            load_initialization(package, digest, parameters, **options)


def known_flat_source(tmp_path):
    parameters, raw, data, request = known_source(tmp_path)
    model = onnx.load_model_from_string(raw)
    graph_input = model.graph.input[0]
    next(node for node in model.graph.node if node.op_type == "Sub").input[0] = "restored_grids"
    model.graph.node.insert(0, helper.make_node("Constant", [], ["flat_shape"],
        value=numpy_helper.from_array(np.array([-1, 2, 4, 4], dtype=np.int64))))
    model.graph.node.insert(1, helper.make_node("Reshape", [graph_input.name, "flat_shape"], ["restored_grids"]))
    del graph_input.type.tensor_type.shape.dim[2:]
    graph_input.type.tensor_type.shape.dim[1].dim_value = 32
    return parameters, model.SerializeToString(), data, request


def test_flat_probe_uses_known_normalized_loss_not_physical_loss(tmp_path):
    parameters, raw, data, request = known_flat_source(tmp_path)
    _, _, report = run_training_probe(raw, parameters, data, request, tmp_path,
        normalization_wrapper=True, flattened_input=True)
    # Physical residuals [2,.5], source scales [2,.25]: normalized MSE (1+4)/2.
    assert report["loss_before_train_mode"] == 2.5


def test_flat_probe_does_not_learn_from_validation_or_test_data(tmp_path):
    parameters, _, raw = flattened_source(tmp_path, batch_norm=True)
    data, request = dataset(tmp_path, parameters)
    _, _, first = run_training_probe(raw, parameters, data, request, tmp_path,
        normalization_wrapper=True, flattened_input=True)
    with np.load(io.BytesIO(data)) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in arrays:
        if not name.startswith("train_"):
            arrays[name] += 10000.
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    changed = output.getvalue()
    request["training_data"]["checksum"] = "sha256:" + hashlib.sha256(changed).hexdigest()
    _, _, second = run_training_probe(raw, parameters, changed, request, tmp_path,
        normalization_wrapper=True, flattened_input=True)
    assert first["dataset_sha256"] != second["dataset_sha256"]
    for key in ("normalization_sha256", "input_layout_sha256", "probe_updated_state_sha256",
                "loss_before_train_mode", "loss_after_eval_mode"):
        assert first[key] == second[key]


@pytest.fixture(scope="module")
def flat_package(tmp_path_factory):
    path = tmp_path_factory.mktemp("flat-package")
    parameters, raw, data, request = known_flat_source(path)
    package, _ = build_initialization(raw, parameters, data, request, path,
        normalization_wrapper=True, flattened_input=True)
    return parameters, package


@pytest.mark.parametrize("fault", ["manifest_layout", "manifest_digest", "probe_layout", "probe_digest",
    "equivalence_layout", "mapping_layout", "manifest_type", "probe_type", "equivalence_type", "mapping_type",
    "source", "target", "weights", "statistics", "probe_contract", "equivalence_contract", "manifest_contract",
    "probe_source", "probe_mapping", "probe_loss", "restored_state", "discarded"])
def test_rehashed_flat_package_still_rejects_changed_semantics(flat_package, fault):
    parameters, package = flat_package
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries.pop("manifest.json"))
    evidence = json.loads(entries["evidence.json"])
    if fault.endswith("_layout") or fault.endswith("_type"):
        where = fault.split("_")[0]
        section = manifest if where == "manifest" else evidence[where]
        section["input_layout"]["grid_shape"] = [2., 4., 4.] if fault.endswith("_type") else [2, 2, 8]
    elif fault.endswith("_digest"):
        section = manifest if fault == "manifest_digest" else evidence["probe"]
        section["input_layout_sha256"] = "0" * 64
    elif fault.endswith("_contract"):
        where = fault.split("_")[0]
        section = manifest if where == "manifest" else evidence[where]
        section["contract"] = section["contract"].replace("flat-", "")
    elif fault == "source":
        model = onnx.load_model_from_string(entries["source.onnx"])
        model.graph.node[0].attribute[0].t.CopyFrom(numpy_helper.from_array(np.array([-1, 2, 2, 8], dtype=np.int64)))
        entries["source.onnx"] = model.SerializeToString()
    elif fault == "target":
        target = json.loads(entries["target.json"])
        target["output_variables"] = list(reversed(target["output_variables"]))
        entries["target.json"] = json.dumps(target).encode()
    elif fault == "weights":
        key = next(name for name in entries if name.startswith("weights/"))
        entries[key] = bytes([entries[key][0] ^ 1]) + entries[key][1:]
    elif fault == "statistics":
        manifest["normalization_parameters"]["input_scale"][0] = 3.
    else:
        field = {"probe_source": "source_sha256", "probe_mapping": "mapping_sha256", "probe_loss": "loss",
                 "restored_state": "restored_initial_state_sha256", "discarded": "probe_updates_discarded"}[fault]
        evidence["probe"][field] = False if fault == "discarded" else "invalid"
    entries["evidence.json"] = json.dumps(evidence).encode()
    # Rehash every transport entry, not just corrupt the ZIP checksum.
    manifest["entries"] = {name: {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                           for name, value in entries.items()}
    entries["manifest.json"] = json.dumps(manifest).encode()
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    changed = output.getvalue()
    with pytest.raises(OnnxImportError):
        load_initialization(changed, hashlib.sha256(changed).hexdigest(), parameters,
            normalization_wrapper=True, flattened_input=True)


@pytest.mark.parametrize("flag", [None, 1, "true"])
def test_package_reader_rejects_nonboolean_flat_selection(flat_package, flag):
    parameters, package = flat_package
    with pytest.raises(OnnxImportError):
        load_initialization(package, hashlib.sha256(package).hexdigest(), parameters,
            normalization_wrapper=True, flattened_input=flag)


@pytest.mark.parametrize("options", [{}, {"normalization_wrapper": True}, {"flattened_input": True},
    {"normalization_wrapper": True, "flattened_input": 1}])
def test_flat_probe_never_infers_missing_or_invalid_modes(tmp_path, options):
    parameters, raw, data, request = known_flat_source(tmp_path)
    with pytest.raises(OnnxImportError):
        run_training_probe(raw, parameters, data, request, tmp_path, **options)


def test_flat_interface_does_not_accept_flat_training_arrays(tmp_path):
    parameters, raw, data, request = known_flat_source(tmp_path)
    with np.load(io.BytesIO(data)) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in arrays:
        if name.endswith("_grids"):
            arrays[name] = arrays[name].reshape(2, -1)
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    changed = output.getvalue()
    request["training_data"]["checksum"] = "sha256:" + hashlib.sha256(changed).hexdigest()
    with pytest.raises(OnnxImportError) as failure:
        run_training_probe(raw, parameters, changed, request, tmp_path,
            normalization_wrapper=True, flattened_input=True)
    assert failure.value.code == "ONNX_PROBE_DATA_INVALID"


def test_flat_probe_rejects_nonfinite_fixed_scale_label_transform(tmp_path):
    parameters, raw, data, request = known_flat_source(tmp_path)
    model = onnx.load_model_from_string(raw)
    scale = next(tensor for tensor in model.graph.initializer if tensor.name == "output_scale")
    scale.CopyFrom(numpy_helper.from_array(np.array([1e-40, .25], dtype=np.float32), scale.name))
    with pytest.raises(OnnxImportError) as failure:
        run_training_probe(model.SerializeToString(), parameters, data, request, tmp_path,
            normalization_wrapper=True, flattened_input=True)
    assert failure.value.code == "ONNX_PROBE_NONFINITE"
