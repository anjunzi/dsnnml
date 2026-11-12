import copy

import numpy as np
import pytest
import torch

from dsnnml._paths import io_path
from dsnnml.models.transformer_anomaly import TransformerAnomalyConfig, TransformerAnomalyDetector
from dsnnml.service.anomaly_snapshot import (
    anomaly_dataset_fingerprint,
    save_anomaly_snapshot,
    validate_anomaly_snapshot,
)
from dsnnml.training.anomaly_data import AnomalyDataset


def _data():
    values = np.arange(32, dtype=np.float32).reshape(4, 4, 2)
    return AnomalyDataset(values.copy(), values.copy() + 1, values.copy() + 2,
                          np.array([0, 0, 1, 1], dtype=np.int64), 4, 2)


def _model(device="cpu"):
    return TransformerAnomalyDetector(TransformerAnomalyConfig(
        n_sensors=2, d_model=8, n_heads=2, n_layers=1, ffn_dim=16, max_len=4, dropout=0.,
    )).to(device).eval()


def _save(path, model):
    return save_anomaly_snapshot(path, model, ["temperature", "pressure"], torch.tensor([2., 3.]),
                                 torch.tensor([1., 2.]), 0.8, 0.99, anomaly_dataset_fingerprint(_data()))


def _snapshot_path(tmp_path, long_path):
    directory = tmp_path
    if long_path:
        while len(str(directory)) < 280:
            directory = directory / "snapshot-long-workspace-segment"
    return directory / "snapshot.pt"


def test_data_identity_is_storage_independent_and_separates_training_from_test(tmp_path):
    data = _data()
    before = torch.get_rng_state().clone()
    identity = anomaly_dataset_fingerprint(data)
    path = tmp_path / "train.npy"
    np.save(path, data.train_windows)
    mapped = AnomalyDataset(np.load(path, mmap_mode="r"), data.calibration_windows,
                            data.test_windows, data.test_labels, 4, 2)
    assert anomaly_dataset_fingerprint(mapped) == identity
    assert torch.equal(before, torch.get_rng_state())
    data.test_windows[0, 0, 0] += 1
    changed = anomaly_dataset_fingerprint(data)
    assert changed["sha256"] != identity["sha256"]
    assert changed["training_sha256"] == identity["training_sha256"]
    data.train_windows[0, 0, 0] += 1
    assert anomaly_dataset_fingerprint(data)["training_sha256"] != identity["training_sha256"]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("long_path", [False, True])
def test_native_roundtrip_is_portable_and_does_not_change_live_model(tmp_path, device, long_path):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = _model(device)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    target = _snapshot_path(tmp_path, long_path)
    path = _save(target, model)
    assert path == target  # Extended IO paths must not become persisted identity.
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    with io_path(path).open("rb") as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=True)
    restored = _model()
    state = validate_anomaly_snapshot(payload, vars(restored.config), ["temperature", "pressure"], restored.state_dict())
    assert all(value.device.type == "cpu" for value in state.values())
    assert all(torch.equal(value, before[key].cpu()) for key, value in state.items())
    restored.load_state_dict(state)
    restored.to(device)
    values = torch.from_numpy(_data().test_windows).to(device)
    with torch.no_grad():
        # Snapshot preservation is exact on the same backend. Cross-device
        # numerical parity is a separate delivery test, not this invariant.
        torch.testing.assert_close(restored(values), model(values), rtol=0, atol=0)
    assert not {"optimizer_state_dict", "completed_epoch", "history", "rng_state"} & set(payload)


@pytest.mark.parametrize("problem", ["schema", "sensors", "bool_dimension", "fingerprint", "missing_tensor",
                                     "extra_tensor", "shape", "dtype", "nan", "zero_scale", "negative_threshold",
                                     "bool_threshold", "test_calibration", "nan_quantile", "fixed_position"])
def test_rejects_invalid_state_without_model_mutation(tmp_path, problem):
    model = _model()
    payload = torch.load(_save(tmp_path / "snapshot.pt", model), map_location="cpu", weights_only=True)
    before = copy.deepcopy(model.state_dict())
    key = "input_proj.weight"
    if problem == "schema":
        payload["schema_version"] = "1.0"
    elif problem == "sensors":
        payload["sensor_variables"].reverse()
    elif problem == "bool_dimension":
        payload["config"]["n_layers"] = True
    elif problem == "fingerprint":
        payload["dataset_fingerprint"]["training_sha256"] = "invalid"
    elif problem == "missing_tensor":
        payload["state_dict"].pop(key)
    elif problem == "extra_tensor":
        payload["state_dict"]["unknown"] = torch.zeros(1)
    elif problem == "shape":
        payload["state_dict"][key] = torch.zeros(1)
    elif problem == "dtype":
        payload["state_dict"][key] = payload["state_dict"][key].double()
    elif problem == "nan":
        payload["state_dict"][key].fill_(float("nan"))
    elif problem == "zero_scale":
        payload["normalization_scale"].zero_()
    elif problem == "negative_threshold":
        payload["threshold"] = -1.
    elif problem == "bool_threshold":
        payload["threshold"] = True
    elif problem == "test_calibration":
        payload["calibration"]["source"] = "test_windows"
    elif problem == "fixed_position":
        payload["state_dict"]["pos_enc.sinusoidal"][0, 0] += .5
    else:
        payload["calibration"]["quantile"] = float("nan")
    with pytest.raises(ValueError):
        validate_anomaly_snapshot(payload, vars(model.config), ["temperature", "pressure"], model.state_dict())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


def test_validation_supports_meta_model_without_materializing_weights(tmp_path):
    model = _model()
    payload = torch.load(_save(tmp_path / "snapshot.pt", model), map_location="cpu", weights_only=True)
    with torch.device("meta"):
        target = TransformerAnomalyDetector(model.config)
    assert validate_anomaly_snapshot(payload, vars(target.config), ["temperature", "pressure"], target.state_dict())


@pytest.mark.parametrize("long_path", [False, True])
def test_failed_replace_preserves_existing_snapshot_and_cleans_partial(tmp_path, monkeypatch, long_path):
    import dsnnml.service.anomaly_snapshot as snapshot

    model = _model()
    path = _save(_snapshot_path(tmp_path, long_path), model)
    before = io_path(path).read_bytes()
    def fail(*args):
        raise OSError("injected disk error")
    monkeypatch.setattr(snapshot.os, "replace", fail)
    with pytest.raises(OSError):
        _save(path, model)
    assert io_path(path).read_bytes() == before
    assert not list(io_path(path.parent).glob(".*.tmp"))


def test_fingerprint_and_save_can_be_canceled(tmp_path):
    def stop():
        raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        anomaly_dataset_fingerprint(_data(), check=stop)
    with pytest.raises(RuntimeError, match="canceled"):
        save_anomaly_snapshot(tmp_path / "snapshot.pt", _model(), [], None, None, None, None, {}, check=stop)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("long_path", [False, True])
def test_cancel_after_temporary_save_does_not_publish_or_damage_previous_snapshot(tmp_path, long_path):
    model = _model()
    path = _save(_snapshot_path(tmp_path, long_path), model)
    original = io_path(path).read_bytes()
    checks = []
    def cancel_after_write():
        checks.append(True)
        if len(checks) == 2:
            assert list(io_path(path.parent).glob(".*.tmp"))
            raise RuntimeError("canceled after write")
    with pytest.raises(RuntimeError, match="canceled after write"):
        save_anomaly_snapshot(path, model, ["temperature", "pressure"], torch.zeros(2), torch.ones(2),
                              0.8, 0.99, anomaly_dataset_fingerprint(_data()), check=cancel_after_write)
    assert io_path(path).read_bytes() == original
    assert not list(io_path(path.parent).glob(".*.tmp"))


@pytest.mark.parametrize("problem", ["nan", "dtype", "shape", "empty", "bad_labels", "label_count"])
def test_fingerprint_rejects_noncanonical_arrays(problem):
    data = _data()
    arrays = {name: getattr(data, name) for name in (
        "train_windows", "calibration_windows", "test_windows", "test_labels",
    )}
    if problem == "nan":
        arrays["train_windows"][0, 0, 0] = float("nan")
    elif problem == "dtype":
        arrays["train_windows"] = arrays["train_windows"].astype("float64")
    elif problem == "shape":
        arrays["train_windows"] = arrays["train_windows"][:, :2]
    elif problem == "empty":
        arrays["train_windows"] = arrays["train_windows"][:0]
    elif problem == "bad_labels":
        arrays["test_labels"][0] = 2
    else:
        arrays["test_labels"] = arrays["test_labels"][:2]
    with pytest.raises(ValueError):
        anomaly_dataset_fingerprint(AnomalyDataset(**arrays, seq_len=4, n_sensors=2))


def test_fixed_position_check_accepts_odd_model_width(tmp_path):
    model = TransformerAnomalyDetector(TransformerAnomalyConfig(
        n_sensors=2, d_model=9, n_heads=3, n_layers=1, ffn_dim=16, max_len=4, dropout=0.,
    ))
    assert _save(tmp_path / "snapshot.pt", model).is_file()
