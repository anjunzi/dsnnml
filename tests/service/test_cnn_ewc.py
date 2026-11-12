"""Parent-bound train-only EWC preparation, no optimizer steps."""

import copy
import hashlib

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
from dsnnml.service.cnn_ewc import prepare_parent_ewc


@pytest.fixture
def case(tmp_path):
    torch.manual_seed(4)
    model = CNNFieldEncoder(CNNFieldConfig(1, [2], 1, 1))
    params = {"input_variables": ["x"], "output_variables": ["y"],
              "grid_height": 2, "grid_width": 2, "channels": [2], "kernel_size": 1}
    arrays = {}
    for split in ("train", "validation", "test"):
        arrays[split + "_grids"] = np.arange(16, dtype=np.float32).reshape(4, 1, 2, 2) / 16
        arrays[split + "_targets"] = np.ones((4, 1), dtype=np.float32)
    path = tmp_path / "old.npz"
    np.savez(path, **arrays)
    ref = ArtifactRef.from_local_file("old", path, kind="dataset", format="npz", metadata={
        "contract_id": "grid-supervised-v1", "dataset_version": "v1",
        "input_variables": ["x"], "output_variables": ["y"]}).to_dict()
    parent = {"schema_version": "1.0", "kind": "inference_snapshot", "component": "CNNFieldEncoder",
              "dataset_sha256": ref["checksum"][7:], "parameters": params,
              "state_dict": copy.deepcopy(model.state_dict()),
              "input_mean": torch.tensor([.2]), "input_scale": torch.tensor([2.]),
              "output_mean": torch.tensor([.3]), "output_scale": torch.tensor([3.])}
    return model, parent, params, ref, path, arrays


def prepare(case, **kwargs):
    model, parent, params, ref, path, _ = case
    return prepare_parent_ewc(model, parent, params, ref, "a" * 64,
        lambda_ewc=2., sample_count=kwargs.pop("sample_count", 3),
        batch_size=kwargs.pop("batch_size", 2), workspace=path.parent, **kwargs)


def test_real_cnn_train_only_matches_manual_normalization(case):
    model, parent, _, _, _, arrays = case
    before = copy.deepcopy(model.state_dict())
    model.conv[1].eval()
    modes = [m.training for m in model.modules()]
    for p in model.parameters():
        p.grad = torch.full_like(p, 7)
    result, report = prepare(case)
    assert report["sample_count"] == 3 and report["batches_seen"] == 2
    assert report["split"] == "train" and report["execution_authorized"] is False
    from dsnnml.training.online import EWC
    manual = EWC(model, 2.)
    x = (torch.from_numpy(arrays["train_grids"][:3]) - .2) / 2
    y = (torch.from_numpy(arrays["train_targets"][:3]) - .3) / 3
    manual.consolidate([(x[:2], y[:2]), (x[2:], y[2:])],
                       lambda m, x, y: (m(x) - y).square().mean())
    for name in result.state.fisher:
        assert torch.equal(result.state.fisher[name], manual.state.fisher[name])
    assert modes == [m.training for m in model.modules()]
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert all((p.grad == 7).all() for p in model.parameters())
    # Change both holdouts and update the fixture's declared parent dataset identity.
    # This isolates row selection, not proof of a real retrained parent's provenance.
    case[-1]["validation_targets"].fill(999)
    case[-1]["test_targets"].fill(-999)
    np.savez(case[-2], **case[-1])
    digest = hashlib.sha256(case[-2].read_bytes()).hexdigest()
    case[3]["checksum"] = "sha256:" + digest
    parent["dataset_sha256"] = digest
    changed, _ = prepare(case)
    assert all(torch.equal(value, changed.state.fisher[name]) for name, value in result.state.fisher.items())


@pytest.mark.parametrize("field,value", [("sample_count", True), ("sample_count", 0),
    ("sample_count", 1025), ("sample_count", 5), ("batch_size", True), ("batch_size", 0), ("batch_size", 33)])
def test_invalid_budget(case, field, value):
    with pytest.raises(ValueError):
        prepare(case, **{field: value})


@pytest.mark.parametrize("change", ["source", "axis", "weights", "file"])
def test_mismatched_sources_fail(case, change):
    if change == "source":
        case[1]["dataset_sha256"] = "b" * 64
    elif change == "axis":
        case[3]["metadata"]["input_variables"] = ["other"]
    elif change == "weights":
        next(case[0].parameters()).data.add_(1)
    else:
        case[-2].write_bytes(b"changed")
    with pytest.raises(ValueError):
        prepare(case)


def test_post_compute_source_change_is_rejected(case):
    def check(point):
        if point == "cnn_ewc_consolidated":
            case[-2].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prepare(case, check=check)


def test_cancellation_restores_model_modes(case):
    modes = [m.training for m in case[0].modules()]
    def check(point):
        if point == "cnn_ewc_train_batch":
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        prepare(case, check=check)
    assert modes == [m.training for m in case[0].modules()]
    assert not list(case[-2].parent.glob("cnn-data-*"))


def test_element_budget_checked_before_forward(case, monkeypatch):
    import dsnnml.service.cnn_ewc as module
    monkeypatch.setattr(module, "MAX_ELEMENTS", 1)
    def forbidden(*args):
        raise AssertionError("forward before budget check")
    monkeypatch.setattr(case[0], "forward", forbidden)
    with pytest.raises(ValueError, match="element budget"):
        prepare(case)
