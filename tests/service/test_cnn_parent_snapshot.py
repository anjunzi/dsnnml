"""Parent checks are shared, read-only, and complete before installing weights."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
from dsnnml.service.cnn_incremental import load_parent, validate_parent_snapshot


@pytest.fixture
def snapshot():
    parameters = {"input_variables": ["pressure", "temperature"], "output_variables": ["mean"],
                  "grid_height": 4, "grid_width": 5, "channels": [4], "kernel_size": 3}
    model = CNNFieldEncoder(CNNFieldConfig(in_channels=2, channels=[4], n_outputs=1))
    state = copy.deepcopy(model.state_dict())
    for name, value in state.items():
        if name.endswith("num_batches_tracked"):
            value.fill_(7)
        elif name.endswith("weight"):
            value.fill_(0.25)
    payload = {"schema_version": "1.0", "kind": "inference_snapshot", "component": "CNNFieldEncoder",
               "dataset_sha256": "a" * 64, "parameters": copy.deepcopy(parameters), "state_dict": state,
               "input_mean": torch.zeros(2), "input_scale": torch.ones(2),
               "output_mean": torch.zeros(1), "output_scale": torch.ones(1)}
    return parameters, model, payload


def test_validation_preserves_model_snapshot_and_rng(snapshot):
    parameters, model, payload = snapshot
    before = copy.deepcopy(model.state_dict())
    parent_before = copy.deepcopy(payload["state_dict"])
    rng = torch.get_rng_state().clone()
    values = validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)
    assert len(values) == 4
    assert values[0] is payload["input_mean"]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert all(torch.equal(value, parent_before[name]) for name, value in payload["state_dict"].items())


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2.0"), ("kind", "training_checkpoint"), ("component", "LSTMBlackbox"),
    ("dataset_sha256", None), ("dataset_sha256", "invalid"), ("dataset_sha256", "b" * 64),
    ("parameters", None), ("state_dict", None), ("state_dict", {}),
    ("input_mean", None), ("output_scale", None),
])
def test_invalid_metadata_is_rejected(snapshot, field, value):
    parameters, model, payload = snapshot
    payload[field] = value
    with pytest.raises(ValueError):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("payload", [None, [], "snapshot", 1])
def test_non_mapping_snapshot_rejected(snapshot, payload):
    parameters, model, _ = snapshot
    with pytest.raises(ValueError, match="CNN inference snapshot"):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("field", ["input_variables", "output_variables", "grid_height", "grid_width",
                                  "channels", "kernel_size"])
def test_architecture_and_axes_are_frozen(snapshot, field):
    parameters, model, payload = snapshot
    payload["parameters"][field] = None
    with pytest.raises(ValueError, match="architecture or physical axis mismatch"):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("defect", ["missing", "extra", "dtype", "shape", "nan", "inf", "meta", "sparse", "negative_var",
                                   "negative_counter", "not_tensor"])
def test_invalid_weights_rejected(snapshot, defect):
    parameters, model, payload = snapshot
    state = payload["state_dict"]
    key = "conv.0.weight"
    if defect == "missing":
        del state[key]
    elif defect == "extra":
        state["unexpected"] = torch.zeros(1)
    elif defect == "dtype":
        state[key] = state[key].double()
    elif defect == "shape":
        state[key] = torch.zeros(1)
    elif defect == "nan":
        state[key].fill_(float("nan"))
    elif defect == "inf":
        state[key].fill_(float("inf"))
    elif defect == "meta":
        state[key] = state[key].to("meta")
    elif defect == "sparse":
        state[key] = state[key].to_sparse()
    elif defect == "negative_var":
        state["conv.1.running_var"].fill_(-1)
    elif defect == "negative_counter":
        state["conv.1.num_batches_tracked"].fill_(-1)
    else:
        state[key] = []
    with pytest.raises(ValueError):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("field", ["input_mean", "input_scale", "output_mean", "output_scale"])
@pytest.mark.parametrize("defect", ["dtype", "shape", "nan", "inf", "meta", "sparse"])
def test_invalid_normalization_rejected(snapshot, field, defect):
    parameters, model, payload = snapshot
    value = payload[field]
    if defect == "dtype":
        payload[field] = value.double()
    elif defect == "shape":
        payload[field] = value.reshape(1, -1)
    elif defect == "sparse":
        payload[field] = value.to_sparse()
    elif defect == "meta":
        payload[field] = value.to("meta")
    elif defect == "inf":
        value.fill_(float("inf"))
    else:
        value.fill_(float("nan"))
    with pytest.raises(ValueError, match="inherited normalization"):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("field", ["input_scale", "output_scale"])
@pytest.mark.parametrize("value", [0, -1])
def test_scale_must_be_positive(snapshot, field, value):
    parameters, model, payload = snapshot
    payload[field].fill_(value)
    with pytest.raises(ValueError, match="inherited normalization"):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "b" * 64)


@pytest.mark.parametrize("valid", [False, True])
def test_loader_validates_before_installing_weights(tmp_path, snapshot, valid):
    parameters, model, payload = snapshot
    parent = tmp_path / "parent"
    (parent / "cnn").mkdir(parents=True)
    (parent / "onnx").mkdir()
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}), encoding="utf-8")
    if not valid:
        payload["output_scale"].zero_()
    checkpoint = parent / "cnn/cnn_field.pt"
    torch.save(payload, checkpoint)
    onnx = parent / "onnx/blackbox_step.onnx"
    onnx.write_bytes(b"pinned artifact; ONNX execution is not the loader's scope")
    raw = checkpoint.read_bytes()
    parameters["incremental"] = {"parent_job_id": "parent", "reason": "test",
                                 "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
                                 "model_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest()}
    context = SimpleNamespace(runtime=SimpleNamespace(local_workspace=lambda: tmp_path / "child"))
    before = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()
    if valid:
        values, lineage = load_parent(context, parameters, model, "b" * 64)
        assert torch.equal(values[0], payload["input_mean"])
        assert lineage["optimizer"] == "new_Adam" and lineage["auto_publish"] is False
        for name, value in model.state_dict().items():
            expected = torch.zeros_like(value) if name.endswith("num_batches_tracked") else payload["state_dict"][name]
            assert torch.equal(value, expected)
    else:
        with pytest.raises(ValueError, match="inherited normalization"):
            load_parent(context, parameters, model, "b" * 64)
        assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert checkpoint.read_bytes() == raw
