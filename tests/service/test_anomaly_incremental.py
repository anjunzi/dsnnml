import copy
import hashlib
import json

import pytest
import torch

from dsnnml.service.anomaly_incremental import load_anomaly_parent, validate_anomaly_parent
from dsnnml.service.anomaly_snapshot import anomaly_dataset_fingerprint
from dsnnml.service.candidate_parent import CandidateParentError
from tests.service.test_anomaly_snapshot import _data, _model, _save

SENSORS = ["temperature", "pressure"]


def _hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def _parent(root):
    parent = root / "parent"
    model = _model()
    path = _save(parent / "anomaly/transformer_anomaly.pt", model)
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}))
    model_path = parent / "onnx/blackbox_step.onnx"
    model_path.parent.mkdir()
    model_path.write_bytes(b"pinned bytes; real ONNX execution belongs to assessment")
    spec = {"parent_job_id": "parent", "reason": "new normal regime",
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return parent, payload, spec


def _new_data():
    data = _data()
    data.train_windows[:] += .5
    return data, anomaly_dataset_fingerprint(data)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_exact_parent_weights_and_frozen_moments_before_first_new_adam_step(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, payload, spec = _parent(tmp_path)
    parent_hashes = _hashes(parent)
    model = _model(device)
    data, fingerprint = _new_data()
    rng = torch.get_rng_state().clone()
    mean, scale, lineage = load_anomaly_parent(tmp_path / "child", spec, model, SENSORS, fingerprint, .99)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in model.state_dict().items())
    assert torch.equal(mean, payload["normalization_mean"])
    assert torch.equal(scale, payload["normalization_scale"])
    assert lineage["optimizer"] == "new_Adam" and not lineage["auto_publish"]
    assert lineage["threshold_policy"] == "recalibrate_normal_windows_same_quantile"
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    assert not optimizer.state
    inputs = ((torch.from_numpy(data.train_windows) - mean) / scale).to(device)
    loss = (model(inputs) - inputs).square().mean()
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in model.state_dict().items())
    assert torch.equal(mean, payload["normalization_mean"]) and torch.equal(scale, payload["normalization_scale"])
    assert _hashes(parent) == parent_hashes


@pytest.mark.parametrize("problem", ["same_training", "only_test_changed", "quantile", "bool_quantile", "bad_fingerprint",
                                     "missing_fingerprint", "sensors", "structure", "fixed_position", "normalization", "nan"])
def test_all_validation_finishes_before_any_parent_state_is_installed(tmp_path, problem):
    parent, payload, spec = _parent(tmp_path)
    model = _model()
    data, fingerprint = _new_data()
    quantile = .99
    if problem == "same_training":
        fingerprint = payload["dataset_fingerprint"]
    elif problem == "only_test_changed":
        data = _data()
        data.test_windows[:] += .5
        fingerprint = anomaly_dataset_fingerprint(data)
    elif problem == "quantile":
        quantile = .9
    elif problem == "bool_quantile":
        quantile = True
    elif problem == "bad_fingerprint":
        fingerprint["training_sha256"] = "bad"
    elif problem == "missing_fingerprint":
        fingerprint = None
    elif problem == "sensors":
        payload["sensor_variables"].reverse()
    elif problem == "structure":
        payload["config"]["n_heads"] = 4  # same tensor sizes, different attention semantics
    elif problem == "fixed_position":
        payload["state_dict"]["pos_enc.sinusoidal"][0, 0] = 1
    elif problem == "normalization":
        payload["normalization_scale"].zero_()
    else:
        payload["state_dict"]["input_proj.weight"].fill_(float("nan"))
    path = parent / "anomaly/transformer_anomaly.pt"
    torch.save(payload, path)
    spec["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    before, files, rng = copy.deepcopy(model.state_dict()), _hashes(parent), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        load_anomaly_parent(tmp_path / "child", spec, model, SENSORS, fingerprint, quantile)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state()) and _hashes(parent) == files


def test_pure_parent_validation_accepts_meta_expected_state(tmp_path):
    _, payload, _ = _parent(tmp_path)
    model = _model()
    expected = {key: value.to("meta") for key, value in model.state_dict().items()}
    assert validate_anomaly_parent(payload, vars(model.config), SENSORS, expected, _new_data()[1], .99) is payload["state_dict"]


@pytest.mark.parametrize("problem", ["status", "identity", "checkpoint_hash", "model_hash", "missing", "self", "traversal"])
def test_untrusted_source_is_rejected_before_decoding(tmp_path, monkeypatch, problem):
    parent, _, spec = _parent(tmp_path)
    workspace = tmp_path / "child"
    if problem == "status":
        (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}))
    elif problem == "identity":
        spec["parent_job_id"] = "wrong"
    elif problem == "checkpoint_hash":
        spec["checkpoint_sha256"] = "0" * 64
    elif problem == "model_hash":
        spec["model_sha256"] = "0" * 64
    elif problem == "missing":
        (parent / "anomaly/transformer_anomaly.pt").unlink()
    elif problem == "self":
        workspace = parent
    else:
        spec["parent_job_id"] = "../parent"
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("untrusted payload decoded"))
    with pytest.raises((ValueError, CandidateParentError)):
        load_anomaly_parent(workspace, spec, _model(), SENSORS, _new_data()[1], .99)
