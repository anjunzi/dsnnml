# tests/training/test_trainer.py
"""训练循环单元测试（小模型快速跑，验证骨架行为而非收敛精度）"""

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.training.data import (
    INPUT_VARIABLES,
    OUTPUT_VARIABLES,
    MockDataConfig,
    make_mock_loaders,
)
from dsnnml.training.trainer import Trainer, TrainerConfig


def _build_model(stats=None):
    cfg = LSTMBlackboxConfig(
        input_dim=7,
        output_dim=3,
        input_variables=list(INPUT_VARIABLES),
        output_variables=list(OUTPUT_VARIABLES),
        hidden_dims=[16, 16],
        seq_len=8,
        dropout=0.0,
        **(stats or {}),
    )
    return LSTMBlackbox(cfg)


def _small_loaders():
    return make_mock_loaders(
        MockDataConfig(n_samples=128, seq_len=8, batch_size=32)
    )


def _trainer(tmp_path, **overrides):
    base = dict(
        epochs=3,
        lr=1e-3,
        early_stopping_patience=10,
        checkpoint_dir=str(tmp_path / "ckpt"),
        device="cpu",
        log_every=100,
        output_variables=list(OUTPUT_VARIABLES),
    )
    base.update(overrides)
    return Trainer(TrainerConfig(**base))


class TestFit:
    def test_fit_runs_and_returns_result(self, tmp_path):
        train, val, _ = _small_loaders()
        model = _build_model()
        result = _trainer(tmp_path).fit(model, train, val)
        assert len(result.history) == 3
        assert result.best_epoch >= 1
        assert result.best_val_loss < float("inf")

    def test_checkpoint_saved(self, tmp_path):
        train, val, _ = _small_loaders()
        model = _build_model()
        result = _trainer(tmp_path).fit(model, train, val)
        assert result.best_checkpoint_path is not None
        from pathlib import Path

        assert Path(result.best_checkpoint_path).exists()

    def test_loss_decreases(self, tmp_path):
        # 用真实归一化统计量，几个 epoch 内训练 loss 应下降
        train, val, _ = _small_loaders()
        stats = _build_model().compute_normalization_stats(train)
        model = _build_model(stats)
        result = _trainer(tmp_path, epochs=8).fit(model, train, val)
        first = result.history[0]["train_loss"]
        last = result.history[-1]["train_loss"]
        assert last < first, f"train_loss 未下降: {first} -> {last}"

    def test_pre_requested_token_stops_before_first_epoch(self, tmp_path):
        train, val, _ = _small_loaders()
        token = CancellationToken()
        token.request("operator stop")

        with pytest.raises(CancellationRequested) as captured:
            _trainer(tmp_path).fit(
                _build_model(),
                train,
                val,
                cancellation_token=token,
            )

        assert captured.value.reason == "operator stop"
        assert captured.value.safe_point == "trainer_epoch_start"


class TestEarlyStopping:
    def test_stops_before_max_epochs(self, tmp_path):
        # patience=1 + 极小 min_delta，loss 不再改善时应提前停
        train, val, _ = _small_loaders()
        model = _build_model()
        result = _trainer(
            tmp_path, epochs=50, early_stopping_patience=1, lr=0.0
        ).fit(model, train, val)
        # lr=0 时第一 epoch 后无改善，应在远早于 50 epoch 停止
        assert len(result.history) < 50


class TestEvaluate:
    def test_evaluate_returns_metrics(self, tmp_path):
        train, _, test = _small_loaders()
        model = _build_model()

        def loss_fn(m, x, y):
            return torch.nn.functional.mse_loss(m(x), y)

        loss, metrics = _trainer(tmp_path).evaluate(model, test, loss_fn)
        assert loss >= 0.0
        assert set(metrics.per_variable.keys()) == set(OUTPUT_VARIABLES)
