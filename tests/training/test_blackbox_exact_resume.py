"""Two-epoch CPU dropout and shuffled-loader recovery; no GPU or network."""

import copy

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import Trainer, TrainerConfig


def setup(root, dedicated=False):
    torch.manual_seed(71)
    model = LSTMBlackbox(LSTMBlackboxConfig(
        input_dim=1, output_dim=1, input_variables=["T3"], output_variables=["T4"],
        hidden_dims=[4, 3], seq_len=2, dropout=.3))
    x = torch.arange(24, dtype=torch.float32).reshape(12, 2, 1) / 10
    dataset = TensorDataset(x, .3 * x + .5)
    train = DataLoader(dataset, batch_size=4, shuffle=True,
                       generator=torch.Generator().manual_seed(8) if dedicated else None)
    validation = DataLoader(dataset, batch_size=4)
    config = TrainerConfig(epochs=2, checkpoint_dir=str(root / "best"), output_variables=["T4"])
    return model, train, validation, config


def run(root, *, source=None, interrupted=False, dedicated=False):
    model, train, validation, config = setup(root, dedicated)
    class CapturingStore(RunCheckpointStore):
        def clear(self):
            self.final_payload, status = self.load(self.root)
            assert status == "restored"
            super().clear()

    store = CapturingStore(root / "progress", component="LSTMBlackbox", node_id="network",
                               execution_fingerprint="fixed-physics", run_id=root.name)

    class Logger:
        def run_start(self, **kwargs):
            pass

        def run_end(self, **kwargs):
            pass

        def epoch(self, record):
            if interrupted and record["epoch"] == 2:
                raise RuntimeError("injected interruption")

    result = Trainer(config).fit(model, train, validation, event_logger=Logger(), resume_store=store,
                                 resume_source_root=source / "progress" if source else None,
                                 resume_source_job_id=source.name if source else "",
                                 require_resume=source is not None,
                                 exact_cpu_resume=True,
                                 data_fingerprint={"fixed": "data"})
    return result, store.final_payload


@pytest.mark.parametrize("dedicated", [False, True])
def test_dropout_shuffle_resume_matches_uninterrupted(tmp_path, dedicated):
    _, expected = run(tmp_path / "continuous", dedicated=dedicated)
    with pytest.raises(RuntimeError, match="injected"):
        run(tmp_path / "failed", interrupted=True, dedicated=dedicated)
    result, actual = run(tmp_path / "retry", source=tmp_path / "failed", dedicated=dedicated)
    assert result.resumed_from_epoch == 1
    assert actual["history"] == expected["history"]
    for name in expected["model_state_dict"]:
        assert torch.equal(actual["model_state_dict"][name], expected["model_state_dict"][name]), name


@pytest.mark.parametrize("mutation", ["rng", "loader_rng", "settings", "weight_nan", "normalization",
                                      "moment_nan", "negative_variance", "step", "scheduler", "best_epoch", "metric_nan"])
def test_invalid_exact_state_rejected_without_mutation(tmp_path, mutation):
    from dsnnml.training.blackbox_resume import validate

    _, payload = run(tmp_path / "baseline")
    model, train, validation, config = setup(tmp_path / "check")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    if mutation == "rng":
        payload["exact_cpu_state"]["torch_rng"] = torch.zeros(2, dtype=torch.uint8)
    elif mutation == "loader_rng":
        payload["exact_cpu_state"]["loader_rng"][0] = torch.get_rng_state()
    elif mutation == "settings":
        payload["exact_cpu_state"]["contract"]["settings"]["lr"] *= 2
    elif mutation == "weight_nan":
        next(iter(payload["model_state_dict"].values())).fill_(float("nan"))
    elif mutation == "normalization":
        payload["model_state_dict"]["input_mean"].add_(1)
    elif mutation in {"moment_nan", "negative_variance", "step"}:
        moments = next(iter(payload["optimizer_state_dict"]["state"].values()))
        if mutation == "moment_nan":
            moments["exp_avg"].fill_(float("nan"))
        elif mutation == "negative_variance":
            moments["exp_avg_sq"].fill_(-1)
        else:
            moments["step"].add_(1)
    elif mutation == "scheduler":
        payload["scheduler_state_dict"]["T_max"] += 1
    elif mutation == "metric_nan":
        payload["best_metrics"]["rmse"] = float("nan")
    else:
        payload["best_epoch"] = 0
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate(payload, model, optimizer, config, (train, validation))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
