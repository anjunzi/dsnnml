import copy
import hashlib
import os

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.service.lstm_snapshot import (
    model_configuration,
    save_lstm_snapshot,
    validate_lstm_snapshot,
    window_dataset_fingerprint,
)


def _model():
    return LSTMBlackbox(LSTMBlackboxConfig(
        input_dim=2, output_dim=1, input_variables=["speed", "fuel"], output_variables=["thrust"],
        hidden_dims=[8, 4], seq_len=4, dropout=0.0,
        input_mean=[2., 3.], input_std=[.5, 2.], output_mean=[4.], output_std=[.3],
    )).eval()


def _loaders(batch_size=2):
    loaders = []
    for count in (3, 4, 5):
        x = torch.arange(count * 4 * 2, dtype=torch.float32).reshape(count, 4, 2)
        y = x[:, :, :1].clone().contiguous() * .2
        loaders.append(DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=True))
    return loaders


def _snapshot(tmp_path):
    model = _model()
    preprocessing = {"seq_len": 4, "stride": 1, "pinn_enabled": False}
    path = tmp_path / "lstm" / "lstm_blackbox.pt"
    save_lstm_snapshot(path, model, preprocessing, window_dataset_fingerprint(_loaders()))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return model, preprocessing, path, payload


def test_fingerprint_is_batch_independent_and_does_not_consume_rng():
    loaders = _loaders()
    other = _loaders(1)
    before = torch.get_rng_state().clone()
    first = window_dataset_fingerprint(loaders)
    assert torch.equal(torch.get_rng_state(), before)
    assert window_dataset_fingerprint(other) == first
    other[-1].dataset.tensors[1][0, 0, 0] += 1
    assert window_dataset_fingerprint(other) != first


@pytest.mark.parametrize("problem", ["nan", "empty", "dtype", "shape", "noncontiguous"])
def test_invalid_window_data_is_rejected(problem):
    loaders = _loaders()
    x, y = loaders[0].dataset.tensors
    if problem == "nan":
        x[0, 0, 0] = float("nan")
    elif problem == "empty":
        x, y = x[:0], y[:0]
    elif problem == "dtype":
        x = x.double()
    elif problem == "shape":
        y = y[:, :2, :]
    else:
        x = x.transpose(1, 2)
        y = torch.ones(x.shape[0], x.shape[1], 1)
    loaders[0] = DataLoader(TensorDataset(x, y))
    with pytest.raises(ValueError):
        window_dataset_fingerprint(loaders)


def test_snapshot_roundtrip_preserves_actual_weights_and_normalization(tmp_path):
    model, preprocessing, _, payload = _snapshot(tmp_path)
    config = copy.deepcopy(payload["model_config"])
    assert config.pop("attention_enabled") is False
    restored = LSTMBlackbox(LSTMBlackboxConfig(**config)).eval()
    before = {key: value.clone() for key, value in restored.state_dict().items()}
    state = validate_lstm_snapshot(payload, model_configuration(restored), preprocessing, restored.state_dict())
    assert all(torch.equal(value, before[key]) for key, value in restored.state_dict().items())
    restored.load_state_dict(state)
    x = _loaders()[0].dataset.tensors[0]
    torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)
    assert "optimizer_state_dict" not in payload and "completed_epoch" not in payload


@pytest.mark.parametrize("problem", ["schema", "kind", "component", "fingerprint", "variables", "bool_dimension",
                                     "preprocessing", "missing_tensor", "extra_tensor", "dtype", "nan", "zero_std"])
def test_snapshot_validation_rejects_bad_identity_or_state_without_modifying_model(tmp_path, problem):
    model, preprocessing, _, payload = _snapshot(tmp_path)
    expected = model_configuration(model)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    if problem in {"schema", "kind", "component"}:
        payload[{"schema": "schema_version", "kind": "kind", "component": "component"}[problem]] = "wrong"
    elif problem == "fingerprint":
        payload["dataset_fingerprint"]["sha256"] = "not-a-digest"
    elif problem == "variables":
        payload["model_config"]["input_variables"].reverse()
    elif problem == "bool_dimension":
        payload["model_config"]["output_dim"] = True
    elif problem == "preprocessing":
        payload["preprocessing"]["stride"] = 2
    elif problem == "missing_tensor":
        payload["state_dict"].pop("input_mean")
    elif problem == "extra_tensor":
        payload["state_dict"]["unknown"] = torch.zeros(1)
    elif problem == "dtype":
        payload["state_dict"]["input_mean"] = payload["state_dict"]["input_mean"].double()
    elif problem == "nan":
        payload["state_dict"]["input_mean"][0] = float("nan")
    else:
        payload["state_dict"]["output_std"].zero_()
    with pytest.raises(ValueError):
        validate_lstm_snapshot(payload, expected, preprocessing, model.state_dict())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_snapshot_atomic_failure_preserves_previous_file_and_cleans_temp(tmp_path, monkeypatch):
    model, preprocessing, path, payload = _snapshot(tmp_path)
    original = hashlib.sha256(path.read_bytes()).hexdigest()
    def fail(*args):
        raise OSError("storage unavailable")
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        save_lstm_snapshot(path, model, preprocessing, payload["dataset_fingerprint"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == original
    assert list(path.parent.glob(".*.tmp")) == []


def test_saving_snapshot_does_not_change_rng_or_live_tensors(tmp_path):
    model = _model()
    fingerprint = window_dataset_fingerprint(_loaders())
    rng = torch.get_rng_state().clone()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    save_lstm_snapshot(tmp_path / "model.pt", model, {}, fingerprint)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_fingerprint_and_snapshot_save_are_cancelable(tmp_path):
    def stop():
        raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        window_dataset_fingerprint(_loaders(), stop)
    with pytest.raises(RuntimeError, match="canceled"):
        save_lstm_snapshot(tmp_path / "model.pt", _model(), {}, {"kind": "lstm-window-tensors-v1", "sha256": "a" * 64}, check=stop)
    assert not (tmp_path / "model.pt").exists()
