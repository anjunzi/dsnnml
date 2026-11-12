from copy import deepcopy

import numpy as np
import pytest
import torch

from dsnnml.models.field_surrogate import FieldSurrogate
from dsnnml.service.field_snapshot import save_field_snapshot, validate_field_snapshot
from tests.service.test_field_surrogate_cancellation import _dataset

FP = "b" * 64


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp("field-snapshot")
    path = _dataset(root / "data.npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    coarse = torch.from_numpy(arrays["coarse_fields"])
    conditions = torch.from_numpy(arrays["conditions"])
    model, report = FieldSurrogate.assemble(coarse[:28], torch.from_numpy(arrays["coarse_coords"]),
        torch.from_numpy(arrays["dense_coords"]), cond_dim=2, n_modes=2, hidden_dims=[4], seq_len=2,
        dropout=0., cond_variables=["a", "b"], field_variables=["pressure"])
    coefficients = model.encode_field(coarse)
    with torch.no_grad():
        model.lstm.input_mean.copy_(conditions[:28].mean(0))
        model.lstm.input_std.copy_(conditions[:28].std(0).clamp_min(1e-6))
        model.lstm.output_mean.copy_(coefficients[:28].mean(0))
        model.lstm.output_std.copy_(coefficients[:28].std(0).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.lstm.parameters(), lr=.001)
    loss = torch.nn.functional.mse_loss(model(conditions[:2].unsqueeze(0)), coefficients[:2].unsqueeze(0))
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        val = float(torch.nn.functional.mse_loss(model(conditions[28:30].unsqueeze(0)), coefficients[28:30].unsqueeze(0)))
    history = [{"epoch": 1, "train_loss": float(loss.detach()), "val_loss": val, "lr": .001}]
    return model, report._asdict(), arrays, history


def save(path, fitted, **kwargs):
    model, report, arrays, history = fitted
    return save_field_snapshot(path, model, report, arrays, history, 1, stride=1,
                                node_id="surrogate", execution_fingerprint=FP, **kwargs)


@pytest.fixture(scope="module")
def payload(tmp_path_factory, fitted):
    path = tmp_path_factory.mktemp("field-snapshot-payload") / "model.pt"
    save(path, fitted)
    return torch.load(path, weights_only=True, map_location="cpu")


def validate(payload, **kwargs):
    return validate_field_snapshot(payload, node_id="surrogate", execution_fingerprint=FP, **kwargs)


def test_independent_cpu_model_preserves_rng_and_payload(payload):
    before = torch.get_rng_state().clone()
    original = deepcopy(payload)
    model = validate(payload)
    assert torch.equal(before, torch.get_rng_state())
    assert not model.training
    for key, value in model.state_dict().items():
        assert value.device.type == "cpu" and value.data_ptr() != payload["state_dict"][key].data_ptr()
        torch.testing.assert_close(value, original["state_dict"][key], rtol=0, atol=0)
    assert torch.isfinite(model.reconstruct(torch.zeros(2, 3, 2))).all()


@pytest.mark.parametrize("problem", ["schema", "extra", "missing", "node", "fingerprint", "config_extra", "dropout",
    "hidden", "huge_hidden", "pod_dim", "rbf_dim", "rbf_c", "state_key", "state_shape", "double", "meta",
    "nan", "basis", "scale", "coordinates", "energy", "report_rows", "report_nan", "history", "best",
    "evidence", "split", "stride_bool"])
def test_corrupted_snapshot_rejected(payload, problem):
    value = deepcopy(payload)
    state = value["state_dict"]
    if problem == "schema":
        value["schema_version"] = "1.0"
    elif problem == "extra":
        value["optimizer"] = {}
    elif problem == "missing":
        del value["training_evidence"]
    elif problem == "node":
        value["node_id"] = "another"
    elif problem == "fingerprint":
        value["execution_fingerprint"] = "a" * 64
    elif problem == "config_extra":
        value["config"]["unknown"] = 1
    elif problem == "dropout":
        value["config"]["dropout"] = float("nan")
    elif problem == "hidden":
        value["config"]["hidden_dims"] = [True]
    elif problem == "huge_hidden":
        value["config"]["hidden_dims"] = [4096] * 3
    elif problem == "pod_dim":
        value["pod_config"]["field_dim"] += 1
    elif problem == "rbf_dim":
        value["rbf_config"]["source_dim"] += 1
    elif problem == "rbf_c":
        value["rbf_shape_parameter"] = 0.
    elif problem == "state_key":
        del state["lstm.input_mean"]
    elif problem == "state_shape":
        state["lstm.input_mean"] = torch.zeros(3)
    elif problem == "double":
        state["lstm.input_mean"] = state["lstm.input_mean"].double()
    elif problem == "meta":
        state["lstm.input_mean"] = state["lstm.input_mean"].to("meta")
    elif problem == "nan":
        state["lstm.input_mean"][0] = float("nan")
    elif problem == "basis":
        state["pod.basis"].zero_()
    elif problem == "scale":
        state["lstm.input_std"][0] = 0.
    elif problem == "coordinates":
        state["rbf.source_coords"][0, 0] += 1
    elif problem == "energy":
        state["pod.explained_var"].zero_()
    elif problem == "report_rows":
        value["fit_report"]["n_snapshots"] += 1
    elif problem == "report_nan":
        value["fit_report"]["rbf_loocv_error"] = float("nan")
    elif problem == "history":
        value["history"][0]["val_loss"] = float("inf")
    elif problem == "best":
        value["best_epoch"] = 2
    elif problem == "evidence":
        value["training_evidence"]["normalization_policy"] = "frozen_parent"
    elif problem == "split":
        value["training_evidence"]["dataset_fingerprint"]["split_sha256"] = "0" * 64
    else:
        value["training_evidence"]["stride"] = True
    with pytest.raises(ValueError):
        validate(value)


def test_tensor_budget_and_cancellation(payload, monkeypatch):
    import dsnnml.service.field_snapshot as module

    monkeypatch.setattr(module, "MAX_FIELD_MODEL_ELEMENTS", 1)
    with pytest.raises(ValueError):
        validate(payload)
    monkeypatch.setattr(module, "MAX_FIELD_MODEL_ELEMENTS", 8_000_000)

    def cancel():
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        validate(payload, check=cancel)


def test_inherited_scaling_cannot_be_saved_as_ordinary_fit(tmp_path, fitted):
    model, report, arrays, history = fitted
    model = deepcopy(model)
    model.lstm.input_std.mul_(2)
    path = tmp_path / "existing.pt"
    path.write_bytes(b"prior")
    with pytest.raises(ValueError, match="actual training rows"):
        save(path, (model, report, arrays, history))
    assert path.read_bytes() == b"prior"


def test_publish_failure_preserves_existing_snapshot(tmp_path, fitted, monkeypatch):
    import dsnnml.service.field_snapshot as module

    path = tmp_path / "model.pt"
    path.write_bytes(b"prior")

    def fail(*args):
        raise OSError("publish failed")

    monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises(OSError, match="publish failed"):
        save(path, fitted)
    assert path.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [path]
