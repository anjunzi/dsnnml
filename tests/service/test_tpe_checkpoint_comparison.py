"""Mutation checks for the numerical recovery acceptance comparator."""

import json

import pytest
import torch

from tests.service.test_tpe_nd_retry_api import _assert_checkpoint_state_equal

FIELDS = ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state",
          "data_loader_generator_state", "cuda_rng_state", "history", "completed_epoch",
          "best_epoch", "best_val_loss", "input_mean", "input_scale", "output_mean", "output_scale")


def _pair(tmp_path, changed=None):
    roots = [tmp_path / name for name in ("baseline", "child")]
    for index, root in enumerate(roots):
        folder = root / "tpe/trial-001/checkpoints/in_progress"
        folder.mkdir(parents=True)
        state = {field: torch.tensor([1.]) for field in FIELDS}
        state.update(model_state_dict={"weight": torch.tensor([1.])},
                     best_state_dict={"weight": torch.tensor([1.])},
                     optimizer_state_dict={"state": {0: {"exp_avg": torch.tensor([1.])}}, "param_groups": [{"lr": .001}]},
                     history=[{"epoch": 1, "loss": .2}], completed_epoch=1, best_epoch=1, best_val_loss=.2,
                     cuda_rng_state=None)
        if index == 1 and changed is not None:
            if changed == "optimizer_state_dict":
                state[changed]["state"][0]["exp_avg"][0] += 1
            elif changed in ("model_state_dict", "best_state_dict"):
                state[changed]["weight"][0] += 1
            elif changed == "history":
                state[changed][0]["loss"] += 1
            elif isinstance(state[changed], torch.Tensor):
                state[changed][0] += 1
            else:
                state[changed] = 9
        torch.save(state, folder / "state.pt")
        (folder / "cnn-resume.json").write_text(json.dumps({"checkpoint_file": "state.pt"}), encoding="utf-8")
    return roots


def test_equal_numerical_checkpoint_is_accepted(tmp_path):
    _assert_checkpoint_state_equal(*_pair(tmp_path), expected_trials=1)


@pytest.mark.parametrize("field", FIELDS)
def test_each_numerical_state_mutation_is_rejected(tmp_path, field):
    roots = _pair(tmp_path, changed=field)
    with pytest.raises(AssertionError):
        _assert_checkpoint_state_equal(*roots, expected_trials=1)


def test_missing_expected_candidate_is_rejected(tmp_path):
    roots = _pair(tmp_path)
    with pytest.raises(AssertionError):
        _assert_checkpoint_state_equal(*roots, expected_trials=2)
