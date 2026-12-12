"""Tiny CPU feature seam, ONNX parity and readonly public validation."""
import copy

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.models.cnn_features import FrozenCNNFeatures
from dsnnml.service.app import create_app
from tests.domain.test_cnn_architecture import draft
from tests.domain.test_cnn_features import structure
from tests.service.test_cnn_api import _request


def model(custom=False, pool="avg"):
    params = structure(custom)
    if custom:
        raw = draft()
        raw["architecture"]["global_pool"] = pool
        params["component_definition"] = validate_cnn_definition(raw, require_digest=False)
    else:
        params.update(channels=[4, 6], kernel_size=3)
    return build_cnn_model(params)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only acceptance"))


@pytest.mark.parametrize("custom,pool", [(False, "avg"), (True, "avg"), (True, "max")])
def test_owned_frozen_features_match_encode_and_onnx_without_touching_source(tmp_path, custom, pool):
    torch.manual_seed(7)
    source = model(custom, pool).train()
    state = copy.deepcopy(source.state_dict())
    original_modes = [m.training for m in source.modules()]
    mean = torch.tensor([10., 200.])
    scale = torch.tensor([2., 20.])
    rng = torch.get_rng_state().clone()
    encoder = FrozenCNNFeatures(source, mean, scale, 3, 4)
    assert torch.equal(rng, torch.get_rng_state())
    assert [m.training for m in source.modules()] == original_modes
    assert all(torch.equal(v, source.state_dict()[k]) for k, v in state.items())
    expected_model = copy.deepcopy(source).eval()
    grids = torch.randn(5, 2, 3, 4) * scale[None, :, None, None] + mean[None, :, None, None]
    with torch.no_grad():
        expected = expected_model.encode((grids - mean[None, :, None, None]) / scale[None, :, None, None])
    flat = grids.flatten(1).requires_grad_(True)
    before = copy.deepcopy(encoder.state_dict())
    encoder.train(True)
    actual = encoder(flat)
    assert not actual.requires_grad and all(not p.requires_grad for p in encoder.parameters())
    assert all(not m.training for m in encoder.modules())
    assert torch.equal(actual, expected)
    assert not any("head" in key for key in encoder.state_dict())
    assert all(torch.equal(v, encoder.state_dict()[k]) for k, v in before.items())
    # A surrounding downstream module may train without changing encoder BN.
    downstream = torch.nn.Sequential(encoder, torch.nn.Linear(6, 1)).train()
    downstream(flat).sum().backward()
    assert downstream[1].weight.grad is not None and flat.grad is None
    assert all(torch.equal(v, encoder.state_dict()[k]) for k, v in before.items())
    with torch.no_grad():
        next(source.conv.parameters()).add_(10)
        mean.add_(10)
        scale.mul_(2)
    assert torch.equal(encoder(flat), expected)  # No references to source state/statistics.
    path = tmp_path / "features.onnx"
    torchscript_export(encoder, flat[:1].detach(), str(path), input_names=["grids"], output_names=["features"],
                      dynamic_axes={"grids": {0: "batch"}, "features": {0: "batch"}}, opset_version=17)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for count in (1, 3, 5):
        got = session.run(None, {"grids": flat[:count].detach().numpy()})[0]
        np.testing.assert_allclose(got, expected[:count].numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("fault", ["mean_width", "scale_zero", "scale_nan", "stats_dtype",
    "weight_nan", "variance", "count", "activation", "feature_dim", "pool", "weights_dtype", "grid"])
def test_invalid_backbone_or_statistics_rejected(fault):
    source = model()
    mean, scale = torch.zeros(2), torch.ones(2)
    height = 3
    if fault == "mean_width":
        mean = torch.zeros(1)
    elif fault == "scale_zero":
        scale[0] = 0
    elif fault == "scale_nan":
        scale[0] = float("nan")
    elif fault == "stats_dtype":
        mean = mean.double()
    elif fault == "weight_nan":
        with torch.no_grad():
            next(source.parameters()).fill_(float("nan"))
    elif fault == "variance":
        source.conv[1].running_var.fill_(-1)
    elif fault == "count":
        source.conv[1].num_batches_tracked.fill_(-1)
    elif fault == "activation":
        source.conv[2] = torch.nn.Tanh()
    elif fault == "feature_dim":
        source.feature_dim = 7
    elif fault == "pool":
        source.pool = torch.nn.AdaptiveMaxPool2d(1)
    elif fault == "weights_dtype":
        source.double()
    else:
        height = True
    with pytest.raises(ValueError):
        FrozenCNNFeatures(source, mean, scale, height, 4)


@pytest.mark.parametrize("value", [torch.zeros(0, 24), torch.zeros(2, 23), torch.zeros(1, 2, 3, 4),
    torch.zeros(2, 24, dtype=torch.float64), torch.full((2, 24), float("nan"))])
def test_bad_physical_input_rejected(value):
    encoder = FrozenCNNFeatures(model(), torch.zeros(2), torch.ones(2), 3, 4)
    with pytest.raises(ValueError):
        encoder(value)


def test_public_feature_preflight_is_readonly_and_does_not_enable_graph_ports(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.nn.Conv2d, "__init__", lambda *a, **kw: pytest.fail("preflight allocated a model"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        endpoint = client.get("/capabilities/component-designs").json()["definitions"][0]["feature_validation_endpoint"]
        assert endpoint == "POST /component-features/cnn/validate"
        for custom, width in ((False, 32), (True, 6)):
            response = client.post("/component-features/cnn/validate", json={"parameters": structure(custom)})
            assert response.status_code == 200 and response.json()["valid"], response.text
            contract = response.json()["feature_contract"]
            assert contract["output_shape"] == [None, width] and not contract["production_port_available"]
        raw = structure()
        raw["checkpoint_path"] = "must-not-read.pt"
        invalid = client.post("/component-features/cnn/validate", json={"parameters": raw}).json()
        assert not invalid["valid"] and invalid["feature_contract"] is None
        assert invalid["error_items"][0]["code"] == "CNN_FEATURE_CONTRACT_INVALID"
        assert client.post("/component-features/cnn/validate", json={"parameters": structure(), "extra": 1}).status_code == 422
        body = _request(tmp_path / "unused.npz")
        body["recipe_snapshot"]["nodes"][0]["output_ports"] = ["features"]
        graph = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]}).json()
        assert not graph["production_ready"]
        assert client.post("/production-orders", json=body).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("mode", ["builtin", "custom", "custom_hpo"])
def test_trained_snapshot_features_bind_selected_structure_and_pinned_statistics(tmp_path, mode):
    from dsnnml.domain.cnn_features import cnn_feature_contract
    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_design import apply_definition
    from tests.service.test_cnn_design_search import configure
    from tests.service.test_cnn_resume import _context, _data

    data = _data(tmp_path / "data.npz")
    context = _context(tmp_path / "run", data, parameters={"epochs": 1})
    if mode == "custom":
        apply_definition(context.payload["parameters"])
    elif mode == "custom_hpo":
        configure(context.payload["parameters"])
        context.payload["parameters"]["epochs"] = 1
    result = execute_cnn_field(context)
    from pathlib import Path

    checkpoint = Path(result.artifacts["checkpoint"])
    before = checkpoint.read_bytes()
    payload = torch.load(checkpoint, weights_only=True)
    source = build_cnn_model(payload["parameters"]).eval()
    source.load_state_dict(payload["state_dict"], strict=True)
    encoder = FrozenCNNFeatures(source, payload["input_mean"], payload["input_scale"], 3, 4)
    allowed = {"input_variables", "output_variables", "grid_height", "grid_width", "channels", "kernel_size", "component_definition"}
    contract = cnn_feature_contract({key: value for key, value in payload["parameters"].items() if key in allowed})
    if mode == "custom_hpo":
        report = result.outputs["summary"]["hpo"]
        best = report["trials"][report["selected_trial"] - 1]["parameters"]
        assert contract["component_identity"]["definition_sha256"] == best["component_definition"]["definition_sha256"]
    with np.load(data) as arrays:
        grids = torch.from_numpy(arrays["test_grids"])
    with torch.no_grad():
        expected = source.encode((grids - payload["input_mean"][None, :, None, None]) / payload["input_scale"][None, :, None, None])
    actual = encoder(grids.flatten(1))
    assert actual.shape == (5, contract["output_shape"][1]) and torch.equal(actual, expected)
    with torch.no_grad():
        for value in source.head.parameters():
            value.fill_(float("nan"))
    assert torch.equal(encoder(grids.flatten(1)), expected)  # Regression head is not the feature path.
    assert checkpoint.read_bytes() == before
