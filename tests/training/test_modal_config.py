import pytest
import torch

from dsnnml.training.modal_training import fit_modal_compensator
from dsnnml.training.trainer import TrainerConfig


@pytest.mark.parametrize("key,value", [("optimizer", "sgd"), ("lr_scheduler", "unknown"),
    ("device", "cuda:0"), ("epochs", 0), ("epochs", True), ("early_stopping_patience", 0),
    ("log_every", 0), ("lr", float("nan")), ("lr", 0), ("lr", True),
    ("early_stopping_min_delta", -1), ("grad_clip", 0), ("grad_clip", float("inf"))])
def test_invalid_config_before_data_rng_or_files(tmp_path, key, value):
    config = TrainerConfig(checkpoint_dir=str(tmp_path / "checkpoints"))
    setattr(config, key, value)
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_modal_compensator(None, None, n_low=1, train_rows=[], validation_rows=[],
                              holdout_rows=[], config=config)
    assert torch.equal(before, torch.get_rng_state())
    assert not list(tmp_path.iterdir())
