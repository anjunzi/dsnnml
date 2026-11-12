"""Registry creation uses live validation; forged references never grant trust."""

import copy
import json
import shutil

import onnx  # noqa: F401 -- Windows native import order
import pytest

from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.training.onnx_import import OnnxImportError
from tests.service.test_onnx_initialization_preview import setup_order
from tests.training.test_onnx_cnn_mapping import export, target
from tests.training.test_onnx_training_probe import dataset


@pytest.fixture(scope="module")
def registration(tmp_path_factory):
    return create_registration(tmp_path_factory.mktemp("registered-onnx"), dimension=2)


def create_registration(directory, dimension):
    import hashlib

    parameters = target(dimension, batch_norm=True)
    _, raw = export(directory, parameters)
    _, request = dataset(directory, parameters)
    store = OnnxInitializationStore(directory / "registry")
    result = store.create(directory / "input.onnx", hashlib.sha256(raw).hexdigest(),
                          target=parameters, training_probe=request)
    return store, result


def local_store(tmp_path, registration):
    source, original = registration
    root = tmp_path / "registry"
    shutil.copytree(source.root, root)
    store = OnnxInitializationStore(root)
    registered = store.get(original["artifact"]["artifact_id"])
    return store, registered


def order_for(tmp_path, registered):
    profile, order, _ = setup_order(tmp_path, (b"unused", {}, registered["target"]))
    order["initialization_source"]["artifact"] = copy.deepcopy(registered["artifact"])
    return profile, order


def test_registry_is_reopenable_and_validates_registered_order(tmp_path, registration):
    store, registered = local_store(tmp_path, registration)
    identifier = registered["artifact"]["artifact_id"]
    assert OnnxInitializationStore(store.root).get(identifier) == registered
    profile, order = order_for(tmp_path, registered)
    report = store.inspect_order(profile, order)
    assert report["service_registration"] == "verified"
    assert not report["training_ready"] and report["pending_checks"] == ["training_admission"]
    assert not list(store.root.glob(".pending-*"))


@pytest.mark.parametrize("fault", ["uri", "version", "id", "checksum"])
def test_client_reference_cannot_replace_registered_identity(tmp_path, registration, fault):
    store, registered = local_store(tmp_path, registration)
    profile, order = order_for(tmp_path, registered)
    reference = order["initialization_source"]["artifact"]
    if fault == "uri":
        source = store.root / reference["artifact_id"] / "initialization.zip"
        dest = tmp_path / "same-bytes.zip"
        shutil.copyfile(source, dest)
        reference["uri"] = dest.as_uri()
    elif fault == "id":
        reference["artifact_id"] = "oni-" + "0" * 32
    elif fault == "checksum":
        reference["checksum"] = "sha256:" + "0" * 64
    else:
        reference["version"] = "2.0"
    with pytest.raises((ValueError, FileNotFoundError)):
        store.inspect_order(profile, order)


def test_corrupted_registered_bytes_rejected(tmp_path, registration):
    store, registered = local_store(tmp_path, registration)
    (store.root / registered["artifact"]["artifact_id"] / "initialization.zip").write_bytes(b"broken")
    with pytest.raises(ValueError):
        store.get(registered["artifact"]["artifact_id"])


def test_registered_state_must_match_actual_package(tmp_path, registration):
    store, registered = local_store(tmp_path, registration)
    path = store.root / registered["artifact"]["artifact_id"] / "record.json"
    record = json.loads(path.read_bytes())
    record["initial_state_sha256"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    profile, order = order_for(tmp_path, registered)
    with pytest.raises(ValueError, match="状态与服务登记不一致"):
        store.inspect_order(profile, order)


def test_failed_registration_leaves_no_published_record(tmp_path):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    _, request = dataset(tmp_path, parameters)
    store = OnnxInitializationStore(tmp_path / "registry")
    with pytest.raises(OnnxImportError):
        store.create(tmp_path / "input.onnx", "0" * 64, target=parameters, training_probe=request)
    assert list(store.root.iterdir()) == []
    assert (tmp_path / "input.onnx").read_bytes() == raw


@pytest.mark.parametrize("identifier", ["../outside", "oni-short", "oni-" + "g" * 32, None])
def test_invalid_identifiers_never_resolve_paths(tmp_path, identifier):
    with pytest.raises(ValueError):
        OnnxInitializationStore(tmp_path).get(identifier)
