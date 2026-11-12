from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dsnnml.export import modal_exporter as module
from dsnnml.training.modal_training import ModalTrainingModel


@pytest.mark.parametrize("mode", ["cancel", "mismatch", "replace"])
def test_failed_export_preserves_existing_delivery(tmp_path, monkeypatch, mode):
    model = ModalTrainingModel(1, 2, 4).train()
    fingerprint = dict(contract="modal-training-v1", hidden=4, loss="raw-coefficient-mse",
                       data={"supervision": {"n_low": 1, "n_high": 2}})
    inputs = torch.ones(3, 1)
    path = tmp_path / "model.onnx"
    module.export_modal_onnx(path, model, fingerprint, inputs)
    original = path.read_bytes()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    calls = []
    def check():
        calls.append(1)
        if mode == "cancel" and len(calls) == 4:
            raise RuntimeError("injected cancel before publish")
    if mode == "mismatch":
        monkeypatch.setattr(module.ort, "InferenceSession", lambda *a, **k: SimpleNamespace(
            run=lambda names, feeds: [np.full((len(feeds["a_low"]), 2), np.nan, dtype=np.float32)]))
    elif mode == "replace":
        def fail(*args):
            raise OSError("injected replace")
        monkeypatch.setattr(module.os, "replace", fail)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        module.export_modal_onnx(path, model, fingerprint, inputs, check=check)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.onnx"]
    assert model.training and all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
