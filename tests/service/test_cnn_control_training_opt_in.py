"""Opt-in three-epoch CPU acceptance, NOT part of default tests.

Set DSNNML_ALLOW_CONTROLLED_CNN_3_EPOCHS=1 only after explicit authorization.
One uninterrupted 3-epoch fit + interruption after 2 epochs + 1 resumed epoch.
Each epoch has one batch of 9 synthetic samples, channels=[2], no GPU.
This constant ONNX fixture tests plumbing, never policy benefit/qualification.
"""

import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_control_adapter import session_for
from tests.service.test_cnn_resume import _card, _context, _data, _Interrupt, _same_training, _store


@pytest.mark.skipif(os.environ.get("DSNNML_ALLOW_CONTROLLED_CNN_3_EPOCHS") != "1",
                    reason="requires explicit minimal three-epoch controlled CNN CPU authorization")
def test_controlled_three_epoch_fit_matches_decision_checkpoint_resume(tmp_path):
    data = _data(tmp_path / "grids.npz")
    parameters = dict(epochs=3, channels=[2], batch_size=9)
    uninterrupted = _context(tmp_path / "uninterrupted", data, parameters=parameters)
    # Inspect latest optimizer/control state after delivery; ordinary success
    # intentionally clears in-progress checkpoints, unlike best-model artifacts.
    uninterrupted.runtime.metadata["defer_cnn_checkpoint_cleanup"] = True
    expected = execute_cnn_field(uninterrupted, _controller=session_for(uninterrupted))
    expected_history = _card(expected)["training"]["history"]
    assert [row["control_outcome"] for row in expected_history] == ["not_due", "accepted", "not_due"]
    assert expected_history[1]["lr"] == .003
    assert expected_history[1]["lr_next"] == pytest.approx(.02)
    assert expected_history[2]["lr"] == expected_history[1]["lr_next"]

    interrupted = _context(tmp_path / "interrupted", data, parameters=parameters)
    interrupted.cancellation_token = _Interrupt(point="cnn_epoch_complete", occurrence=2)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(interrupted, _controller=session_for(interrupted))
    store = _store(interrupted)
    checkpoint, status = store.load(store.root)
    assert status == "restored" and checkpoint["completed_epoch"] == 2
    assert checkpoint["control_decision"]["outcome"] == "accepted"
    assert checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] == expected_history[1]["lr_next"]
    assert checkpoint["control_decision"]["observation"]["gradient_l2_before_clip"] >= 0
    assert not (interrupted.runtime.local_workspace() / "card.json").exists()

    resumed_context = _context(tmp_path / "interrupted", data, parameters=parameters)
    resumed_context.runtime.metadata["defer_cnn_checkpoint_cleanup"] = True
    resumed = execute_cnn_field(resumed_context, _controller=session_for(resumed_context))
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 2
    _same_training(expected, resumed)
    final_checkpoint, status = store.load(store.root)
    expected_store = _store(uninterrupted)
    final_expected, expected_status = expected_store.load(expected_store.root)
    assert status == expected_status == "restored"
    assert final_checkpoint["completed_epoch"] == 3
    assert final_checkpoint["history"] == expected_history
    for key, tensor in final_expected["model_state_dict"].items():
        assert torch.equal(final_checkpoint["model_state_dict"][key], tensor)
    assert final_checkpoint["optimizer_state_dict"]["param_groups"] == final_expected["optimizer_state_dict"]["param_groups"]
    for key, moments in final_expected["optimizer_state_dict"]["state"].items():
        for name, tensor in moments.items():
            assert torch.equal(final_checkpoint["optimizer_state_dict"]["state"][key][name], tensor)
