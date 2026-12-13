"""Tiny CPU compute-path proof, not production/recovery acceptance."""
import copy
import json

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.cnn_features import FrozenCNNFeatures
from dsnnml.models.cnn_temporal import FrozenCNNLSTM
from dsnnml.service.app import create_app
from dsnnml.training.cnn_temporal_data import load_grid_sequence
from scripts.generate_cnn_temporal_sample import generate, sample_parameters
from tests.service.test_cnn_features import model as cnn_model


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only test"))


def encoder(custom=False):
    return FrozenCNNFeatures(cnn_model(custom), torch.tensor([20., 100.]), torch.tensor([2., 10.]), 3, 4)


@pytest.mark.parametrize("custom", [False, True])
def test_minimal_train_only_lstm_and_complete_physical_onnx_parity(tmp_path, custom):
    request = json.loads(generate(tmp_path).read_text(encoding="utf-8"))
    data = load_grid_sequence(tmp_path / "grid_sequence.npz", request["parameters"])
    mean, scale = (torch.from_numpy(v) for v in data.target_statistics())
    original = encoder(custom)
    frozen = copy.deepcopy(original.state_dict())
    network = FrozenCNNLSTM(original, 2, mean, scale, hidden_dims=[4, 3], dropout=.1)
    initial = copy.deepcopy(network.network.state_dict())
    optimizer = torch.optim.Adam(network.network.parameters(), lr=.001)
    for _ in range(2):
        network.train()
        for index in range(0, len(data.target_indices["train"]), 2):
            windows = [data.window("train", i) for i in range(index, min(index+2, len(data.target_indices["train"])))]
            x = torch.from_numpy(np.stack([w[0].reshape(-1) for w in windows]))
            y = torch.from_numpy(np.stack([w[1] for w in windows]))
            optimizer.zero_grad()
            loss = (((network(x) - y) / scale) ** 2).mean()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
    assert any(not torch.equal(v, network.network.state_dict()[k]) for k, v in initial.items())
    assert all(torch.equal(v, network.encoder.state_dict()[k]) and torch.equal(v, original.state_dict()[k]) for k, v in frozen.items())
    assert all(p.grad is None for p in network.encoder.parameters())
    assert all(not m.training for m in network.encoder.modules())
    network.eval()
    histories = torch.from_numpy(np.stack([data.window("test", i)[0].reshape(-1) for i in range(3)]))
    expected = network(histories).detach()
    features = network.encoder(histories.reshape(-1, 24)).reshape(3, 2, 6).requires_grad_(True)
    cached = network.forward_features(features)
    torch.testing.assert_close(cached, expected, rtol=0, atol=0)
    cached.sum().backward()
    assert features.grad is None
    path = tmp_path / "cnn_lstm.onnx"
    torchscript_export(network, histories[:1], str(path), input_names=["grid_history"], output_names=["next_targets"],
        dynamic_axes={"grid_history": {0: "batch"}, "next_targets": {0: "batch"}}, opset_version=17)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for count in (1, 2, 3):
        actual = session.run(None, {"grid_history": histories[:count].numpy()})[0]
        np.testing.assert_allclose(actual, expected[:count].numpy(), rtol=1e-4, atol=1e-5)
    # Native state roundtrip is NOT an optimizer/RNG/progress recovery claim.
    copy_model = FrozenCNNLSTM(original, 2, mean, scale, hidden_dims=[4, 3], dropout=.1).eval()
    copy_model.load_state_dict(network.state_dict(), strict=True)
    torch.testing.assert_close(copy_model(histories), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["length_bool", "length_large", "hidden_empty", "hidden_bool", "hidden_large",
    "dropout_nan", "dropout_large", "scale_zero", "mean_nan", "stats_shape", "stats_dtype"])
def test_model_parameters_fail_closed(fault):
    kwargs = dict(sequence_length=2, target_mean=torch.zeros(1), target_scale=torch.ones(1), hidden_dims=[4], dropout=0.)
    changes = {
        "length_bool": ("sequence_length", True), "length_large": ("sequence_length", 1025),
        "hidden_empty": ("hidden_dims", []), "hidden_bool": ("hidden_dims", [True]),
        "hidden_large": ("hidden_dims", [513]), "dropout_nan": ("dropout", float("nan")),
        "dropout_large": ("dropout", .9), "scale_zero": ("target_scale", torch.zeros(1)),
        "mean_nan": ("target_mean", torch.tensor([float("nan")])),
        "stats_shape": ("target_scale", torch.ones(2)), "stats_dtype": ("target_mean", torch.zeros(1, dtype=torch.float64)),
    }
    key, value = changes[fault]
    kwargs[key] = value
    with pytest.raises(ValueError):
        FrozenCNNLSTM(encoder(), **kwargs)


@pytest.mark.parametrize("bad", [torch.zeros(1, 24), torch.zeros(0, 48), torch.zeros(1, 2, 24),
    torch.zeros(1, 48, dtype=torch.float64), torch.full((1, 48), float("nan"))])
def test_bad_history_cannot_silently_reshape_as_different_batch(bad):
    model = FrozenCNNLSTM(encoder(), 2, torch.zeros(1), torch.ones(1))
    with pytest.raises(ValueError):
        model(bad)


def test_explicit_target_statistics_are_not_silently_clamped():
    scale = torch.tensor([1e-9])
    model = FrozenCNNLSTM(encoder(), 2, torch.zeros(1), scale)
    torch.testing.assert_close(model.network.output_std, scale, rtol=0, atol=0)
    scale.mul_(10)
    assert model.network.output_std.item() != scale.item()


def test_public_preflight_contract_and_source_immutability(tmp_path, monkeypatch):
    request_path = generate(tmp_path / "sample")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    source = tmp_path / "sample/grid_sequence.npz"
    before = source.read_bytes()
    monkeypatch.setattr(torch.nn.Conv2d, "__init__", lambda *a, **kw: pytest.fail("preflight initialized a CNN"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        cap = client.get("/capabilities/cnn-temporal").json()
        assert cap["status"] == "production_cpu_cuda" and cap["production_training_supported"]
        assert cap["supported_devices"] == cap["graph_contract"]["supported_devices"] == ["cpu", "cuda:N"]
        assert cap["parameters_schema"]["properties"]["sequence_length"]["maximum"] == 1024
        response = client.post("/component-features/cnn/temporal-data/validate", json=request)
        assert response.status_code == 200 and response.json()["valid"], response.text
        assert response.json()["report"]["window_counts"] == {"train": 6, "validation": 3, "test": 3}
        assert not response.json()["report"]["encoder_data_independence_verified"]
        assert response.json()["production_training_supported"]
        assert client.get("/jobs").json()["jobs"] == [] and source.read_bytes() == before
        assert client.post("/component-features/cnn/temporal-data/validate", json={**request, "epochs": 2}).status_code == 422
    with pytest.raises(FileExistsError):
        generate(tmp_path / "sample")
    assert source.read_bytes() == before


@pytest.mark.parametrize("fault", ["checksum", "missing_checksum", "version", "contract", "variables", "remote", "kind", "format", "parameter"])
def test_bad_public_request_returns_structured_failure_without_job(tmp_path, fault):
    request = json.loads(generate(tmp_path / "sample").read_text(encoding="utf-8"))
    ref = request["artifact"]
    if fault == "checksum":
        ref["checksum"] = "0" * 64
    elif fault == "missing_checksum":
        ref.pop("checksum")
    elif fault == "version":
        ref["version"] = ""
    elif fault == "contract":
        ref["metadata"]["contract_id"] = "grid-supervised-v1"
    elif fault == "variables":
        ref["metadata"]["input_variables"].reverse()
    elif fault == "remote":
        ref["uri"] = "https://example.invalid/data.npz"
    elif fault == "kind":
        ref["kind"] = "model"
    elif fault == "format":
        ref["format"] = "pickle"
    else:
        request["parameters"]["sequence_length"] = True
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/component-features/cnn/temporal-data/validate", json=request)
        assert response.status_code == 200 and not response.json()["valid"], response.text
        assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_DATA_INVALID"
        assert response.json()["report"] is None and client.get("/jobs").json()["jobs"] == []


def test_capability_is_owned_and_matches_parameter_contract():
    from dsnnml.domain.cnn_temporal import cnn_temporal_capability, temporal_parameters

    cap = cnn_temporal_capability()
    cap["arrays"]["grids"]["shape"][0] = "modified"
    assert cnn_temporal_capability()["arrays"]["grids"]["shape"][0] == "T"
    assert temporal_parameters(sample_parameters()) == sample_parameters()


def test_corrupt_deflate_read_is_structured_not_internal_server_error(tmp_path, monkeypatch):
    import zipfile
    import zlib

    request = json.loads(generate(tmp_path / "sample").read_text(encoding="utf-8"))
    def fail(*args, **kwargs):
        raise zlib.error("invalid compressed data")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        monkeypatch.setattr(zipfile.ZipExtFile, "_read1", fail)
        response = client.post("/component-features/cnn/temporal-data/validate", json=request)
        assert response.status_code == 200 and not response.json()["valid"]
        assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_DATA_INVALID"
