"""One two-row CPU step per probe; disposable state and partition separation."""

import copy
import hashlib

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_training_probe import run_training_probe
from tests.training.test_onnx_cnn_mapping import export, target


def dataset(tmp_path, parameters, *, test_shift=0.):
    dimension = len([k for k in parameters if k.startswith("grid_")])
    rng = np.random.default_rng(319)
    arrays = {}
    for split in ("train", "validation", "test"):
        values = rng.uniform(-1., 1., (2, 2, *([4] * dimension))).astype(np.float32)
        arrays[split + "_grids"] = values
        arrays[split + "_targets"] = values.mean(axis=tuple(range(2, values.ndim))) + .5
    arrays["test_targets"] += test_shift
    path = tmp_path / "data.npz"
    np.savez_compressed(path, **arrays)
    artifact = ArtifactRef.from_local_file("probe-data", path, kind="dataset", format="npz",
        metadata={"contract_id": "grid-supervised-v1", "input_variables": parameters["input_variables"],
                  "target_variables": parameters["output_variables"]})
    return path.read_bytes(), {"training_data": artifact.to_dict(), "split": "train"}


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_one_update_is_discarded_and_original_state_can_be_rebuilt(tmp_path, monkeypatch, dimension, batch_norm):
    parameters = target(dimension, batch_norm)
    _, raw = export(tmp_path, parameters)
    data, request = dataset(tmp_path, parameters)
    rng = torch.get_rng_state().clone()
    calls = []
    original = torch.optim.Adam.step
    def step(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    mapping, equivalence, report = run_training_probe(raw, parameters, data, request, tmp_path)
    assert calls == [1] and torch.equal(rng, torch.get_rng_state())
    assert report["training_probe_status"] == "passed" and report["probe_updates_discarded"]
    assert not report["training_ready"] and report["steps"] == 1 and report["row_indices"] == [0, 1]
    assert report["initial_state_sha256"] == report["restored_initial_state_sha256"] == mapping["mapped_state_sha256"]
    assert report["probe_updated_state_sha256"] != report["initial_state_sha256"]
    assert report["equivalence_sha256"] == equivalence["equivalence_sha256"]
    assert not list(tmp_path.glob("*.pt"))
    assert (tmp_path / "data.npz").read_bytes() == data and (tmp_path / "input.onnx").read_bytes() == raw


def test_test_labels_do_not_change_gradient_update(tmp_path):
    parameters = target(batch_norm=True)
    _, raw = export(tmp_path, parameters)
    data, request = dataset(tmp_path, parameters)
    _, _, first = run_training_probe(raw, parameters, data, request, tmp_path)
    data, request = dataset(tmp_path, parameters, test_shift=10000.)
    _, _, second = run_training_probe(raw, parameters, data, request, tmp_path)
    assert first["dataset_sha256"] != second["dataset_sha256"]
    for key in ("input_sha256", "target_sha256", "probe_updated_state_sha256", "max_abs_gradient",
                "loss_before_train_mode", "loss_after_eval_mode"):
        assert first[key] == second[key]


@pytest.mark.parametrize("fault", ["test", "validation", "checksum", "variables", "version", "format"])
def test_bad_request_rejected_before_any_probe(tmp_path, monkeypatch, fault):
    from dsnnml.training import onnx_training_probe

    parameters = target()
    data, request = dataset(tmp_path, parameters)
    request = copy.deepcopy(request)
    if fault in {"test", "validation"}:
        request["split"] = fault
    elif fault == "checksum":
        request["training_data"]["checksum"] = "sha256:" + "0" * 64
    elif fault == "variables":
        request["training_data"]["metadata"]["input_variables"].reverse()
    elif fault == "version":
        request["training_data"].pop("version")
    else:
        request["training_data"]["format"] = "csv"
    def forbidden(*args, **kwargs):
        pytest.fail("invalid data must be rejected before initial equivalence or training")
    monkeypatch.setattr(onnx_training_probe, "verify_initial_equivalence", forbidden)
    with pytest.raises(OnnxImportError):
        run_training_probe(b"unused", parameters, data, request, tmp_path)


@pytest.mark.parametrize("fault,code", [("no_update", "ONNX_PROBE_UPDATE_NOT_OBSERVED"),
    ("nonfinite", "ONNX_PROBE_NONFINITE"), ("missing_gradient", "ONNX_PROBE_GRADIENT_INVALID")])
def test_invalid_training_observation_is_not_approved(tmp_path, monkeypatch, fault, code):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    data, request = dataset(tmp_path, parameters)
    if fault == "missing_gradient":
        monkeypatch.setattr(torch.Tensor, "backward", lambda *args, **kwargs: None)
    else:
        def step(self, *args, **kwargs):
            if fault == "nonfinite":
                with torch.no_grad():
                    self.param_groups[0]["params"][0].fill_(float("nan"))
        monkeypatch.setattr(torch.optim.Adam, "step", step)
    with pytest.raises(OnnxImportError) as error:
        run_training_probe(raw, parameters, data, request, tmp_path)
    assert error.value.code == code


def test_real_isolated_probe_returns_evidence_not_weights(tmp_path):
    parameters = target(2, True)
    _, raw = export(tmp_path, parameters)
    data, request = dataset(tmp_path, parameters)
    result = inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, verify_equivalence=True, training_probe=request)
    report = result["training_probe"]
    assert report["training_probe_status"] == "passed" and report["probe_updates_discarded"]
    assert not result["training_ready"] and result["pending_checks"] == report["pending_checks"]
    assert "state_dict" not in str(result) and not list(tmp_path.glob("*.pt"))
    assert (tmp_path / "data.npz").read_bytes() == data


def test_changed_source_after_isolated_probe_is_not_accepted(tmp_path, monkeypatch):
    from dsnnml.service import onnx_import_preview

    parameters = target()
    _, raw = export(tmp_path, parameters)
    data, request = dataset(tmp_path, parameters)
    original = onnx_import_preview.subprocess.run
    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        (tmp_path / "data.npz").write_bytes(data + b"changed")
        return result
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", change)
    try:
        with pytest.raises(OnnxImportError) as error:
            inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
                target=parameters, verify_equivalence=True, training_probe=request)
        assert error.value.code == "ONNX_PROBE_DATA_CHANGED"
    finally:
        (tmp_path / "data.npz").write_bytes(data)


def test_probe_requires_explicit_initial_equivalence_before_process_start(tmp_path, monkeypatch):
    from dsnnml.service import onnx_import_preview

    def forbidden(*args, **kwargs):
        pytest.fail("invalid probe mode must not start a process")
    monkeypatch.setattr(onnx_import_preview.subprocess, "run", forbidden)
    with pytest.raises(OnnxImportError) as error:
        inspect_local_onnx(tmp_path / "unused", "0" * 64, target=target(), training_probe={})
    assert error.value.code == "ONNX_CNN_TARGET_INVALID"
