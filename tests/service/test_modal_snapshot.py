import copy

import pytest
import torch

from dsnnml.service.modal_snapshot import save_modal_snapshot, validate_modal_snapshot
from dsnnml.training.modal_training import ModalTrainingModel


def fixture(tmp_path):
    model = ModalTrainingModel(1, 2, 4)
    identity = dict(contract="modal-training-v1", hidden=4, loss="raw-coefficient-mse",
                    data={"supervision": {"n_low": 1, "n_high": 2}})
    path = save_modal_snapshot(tmp_path / "modal.pt", model, identity)
    return model, identity, path


def test_restricted_load_and_exact_weights(tmp_path):
    model, identity, path = fixture(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = validate_modal_snapshot(payload, model, identity)
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in state.items())
    assert not payload["resume_supported"]


@pytest.mark.parametrize("change", ["identity", "nan", "scale", "key"])
def test_snapshot_rejects_changes(tmp_path, change):
    model, identity, path = fixture(tmp_path)
    payload = torch.load(path, weights_only=True)
    if change == "identity":
        payload["training_fingerprint"] = dict(identity, source="other")
    elif change == "nan":
        payload["state_dict"]["net.0.weight"].fill_(float("nan"))
    elif change == "scale":
        payload["state_dict"]["output_std"].fill_(2)
    else:
        payload["state_dict"].pop("net.0.bias")
    with pytest.raises(ValueError):
        validate_modal_snapshot(payload, model, identity)


def test_cancel_before_publish_preserves_original(tmp_path):
    model, identity, path = fixture(tmp_path)
    before = path.read_bytes()
    calls = []
    def check():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("cancel")
    with pytest.raises(RuntimeError, match="cancel"):
        save_modal_snapshot(path, model, copy.deepcopy(identity), check=check)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["modal.pt"]
