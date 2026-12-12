#!/usr/bin/env python3
# scripts/train_steady_baseline.py
"""
Phase 2 里程碑 1：稳态 LSTM 基线训练。

流程：
  1. MockLoader 造确定性稳态合成数据
  2. 无统计量建模 → compute_normalization_stats(train) → 写回 → 重建模型
  3. Trainer.fit（归一化空间 MSE + 余弦退火 + early stopping）
  4. 测试集评估，断言稳态 R² > 0.98

用法：
  .venv/Scripts/python.exe scripts/train_steady_baseline.py
  .venv/Scripts/python.exe scripts/train_steady_baseline.py cuda
"""

from __future__ import annotations

import logging
import sys
import tempfile
import typing as _typing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_steady")

R2_TARGET = 0.98


def run(device: str = "cpu", output_dir: _typing.Union[str, None] = None) -> bool:
    import torch

    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    from dsnnml.training.data import (
        INPUT_VARIABLES,
        OUTPUT_VARIABLES,
        MockDataConfig,
        make_mock_loaders,
    )
    from dsnnml.training.trainer import Trainer, TrainerConfig

    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_train_steady")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 1. 数据 ────────────────────────────────────────────────
    logger.info(sep)
    logger.info("Step 1: 造稳态合成数据 (MockLoader)")
    logger.info(sep)
    data_cfg = MockDataConfig(n_samples=2000, seq_len=32, batch_size=64)
    train_loader, val_loader, test_loader = make_mock_loaders(data_cfg)
    logger.info(
        f"样本数: train≈{int(2000*0.7)} val≈{int(2000*0.15)} test≈{int(2000*0.15)}, "
        f"seq_len={data_cfg.seq_len}"
    )

    # ── 2. 建模 + 归一化统计量 ─────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: 建模 + 从训练数据计算归一化统计量")
    logger.info(sep)

    def build(stats: _typing.Union[dict, None]) -> LSTMBlackbox:
        cfg = LSTMBlackboxConfig(
            input_dim=7, output_dim=3,
            input_variables=list(INPUT_VARIABLES),
            output_variables=list(OUTPUT_VARIABLES),
            hidden_dims=[128, 128, 64], seq_len=data_cfg.seq_len, dropout=0.1,
            **(stats or {}),
        )
        return LSTMBlackbox(cfg)

    tmp_model = build(None)
    stats = tmp_model.compute_normalization_stats(train_loader)
    logger.info(f"input_mean≈{[round(v,2) for v in stats['input_mean']]}")
    logger.info(f"output_mean≈{[round(v,4) for v in stats['output_mean']]}")
    model = build(stats).to(device)
    logger.info(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ── 3. 训练 ────────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 训练")
    logger.info(sep)
    trainer = Trainer(TrainerConfig(
        epochs=80, lr=3.0e-4, lr_scheduler="cosine",
        early_stopping_patience=15,
        checkpoint_dir=str(out / "checkpoints"),
        device=device, log_every=10,
        output_variables=list(OUTPUT_VARIABLES),
    ))
    result = trainer.fit(model, train_loader, val_loader)
    logger.info(
        f"训练结束: best epoch={result.best_epoch}, "
        f"best val_loss={result.best_val_loss:.4e}"
    )

    # ── 4. 测试集评估 ──────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 4: 测试集评估")
    logger.info(sep)
    _, test_metrics = trainer.evaluate(
        model, test_loader,
        loss_fn=lambda m, x, y: torch.nn.functional.mse_loss(m(x), y),  # 仅用于占位
    )
    logger.info("\n" + test_metrics.summary())

    passed = test_metrics.r2 > R2_TARGET
    logger.info("")
    logger.info(sep)
    if passed:
        logger.info(f"✓ 稳态 R²={test_metrics.r2:.4f} > {R2_TARGET} — 里程碑 1 达成")
    else:
        logger.info(f"✗ 稳态 R²={test_metrics.r2:.4f} ≤ {R2_TARGET} — 未达标")
    logger.info(sep)
    return passed


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
