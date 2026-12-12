#!/usr/bin/env python3
# scripts/train_transient_baseline.py
"""
Phase 2 里程碑 2：过渡态 LSTM 时序扩展训练。

流程：
  1. 过渡态 MockLoader：工况点序列内阶跃 + 输出一阶惯性弛豫
  2. compute_normalization_stats(train) → 重建模型
  3. Trainer.fit（归一化空间 MSE + 余弦退火 + early stopping）
  4. 测试集评估，断言过渡态 R² > 0.95
  5. 无记忆静态基线对照：直接预测瞬时平衡值 f(x_t)，证明 LSTM 赚到了时序信息

用法：
  .venv/Scripts/python.exe scripts/train_transient_baseline.py
  .venv/Scripts/python.exe scripts/train_transient_baseline.py cuda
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
logger = logging.getLogger("train_transient")

R2_TARGET = 0.95


def run(device: str = "cpu", output_dir: _typing.Union[str, None] = None) -> bool:
    import torch

    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    from dsnnml.training.data import (
        INPUT_VARIABLES,
        OUTPUT_VARIABLES,
        TransientDataConfig,
        _steady_outputs,
        make_transient_loaders,
    )
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.trainer import Trainer, TrainerConfig

    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_train_transient")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 1. 数据 ────────────────────────────────────────────────
    logger.info(sep)
    logger.info("Step 1: 造过渡态合成数据（阶跃工况 + 一阶惯性弛豫）")
    logger.info(sep)
    data_cfg = TransientDataConfig(n_samples=2000, seq_len=64, batch_size=64)
    train_loader, val_loader, test_loader = make_transient_loaders(data_cfg)
    logger.info(
        f"样本数: train≈{int(2000*0.7)} val≈{int(2000*0.15)} test≈{int(2000*0.15)}, "
        f"seq_len={data_cfg.seq_len}, 段数={data_cfg.n_segments}, "
        f"τ(步)={data_cfg.tau_steps}"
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

    stats = build(None).compute_normalization_stats(train_loader)
    model = build(stats).to(device)
    logger.info(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ── 3. 训练 ────────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 训练")
    logger.info(sep)
    trainer = Trainer(TrainerConfig(
        epochs=100, lr=3.0e-4, lr_scheduler="cosine",
        early_stopping_patience=20,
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
    logger.info("Step 4: 测试集评估 + 无记忆静态基线对照")
    logger.info(sep)

    model.eval()
    lstm_preds, static_preds, targets = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            lstm_preds.append(model(x).cpu())
            static_preds.append(_steady_outputs(x.cpu()))  # 无记忆：瞬时平衡值
            targets.append(y)
    lstm_pred = torch.cat(lstm_preds)
    static_pred = torch.cat(static_preds)
    target = torch.cat(targets)

    lstm_metrics = compute_metrics(lstm_pred, target, list(OUTPUT_VARIABLES))
    static_metrics = compute_metrics(static_pred, target, list(OUTPUT_VARIABLES))

    logger.info("LSTM（有记忆）:")
    logger.info("\n" + lstm_metrics.summary())
    logger.info("")
    logger.info("静态基线（无记忆，直接预测 f(x_t)）:")
    logger.info("\n" + static_metrics.summary())

    gain = lstm_metrics.r2 - static_metrics.r2
    logger.info("")
    logger.info(
        f"时序增益: ΔR² = {lstm_metrics.r2:.4f} - {static_metrics.r2:.4f} "
        f"= {gain:+.4f}"
    )

    passed = lstm_metrics.r2 > R2_TARGET
    beats_static = lstm_metrics.r2 > static_metrics.r2
    logger.info("")
    logger.info(sep)
    if passed and beats_static:
        logger.info(
            f"✓ 过渡态 R²={lstm_metrics.r2:.4f} > {R2_TARGET} 且优于静态基线 "
            f"— 里程碑 2 达成"
        )
    elif passed:
        logger.info(
            f"⚠ 过渡态 R²={lstm_metrics.r2:.4f} > {R2_TARGET} 但未明显超过静态基线 "
            f"（数据动态性不足，检查 τ）"
        )
    else:
        logger.info(f"✗ 过渡态 R²={lstm_metrics.r2:.4f} ≤ {R2_TARGET} — 未达标")
    logger.info(sep)
    return passed and beats_static


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
