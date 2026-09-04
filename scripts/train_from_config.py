#!/usr/bin/env python3
# scripts/train_from_config.py
"""
对外接口三件套端到端演示：config → build → train → log → card。

打通"后端给一份 YAML 配置，DSNNML 跑完训练并回传日志 + 模型卡片"的完整链路：

  1. ConfigParser.parse(subject.yaml)        → TrainingConfig（校验 + 变量替换）
  2. builder.build_model / build_constraints → LSTMBlackbox + 物理约束列表
  3. builder.build_trainer_config            → TrainerConfig
  4. compute_normalization_stats             → 重建模型（统计量写回 buffer）
  5. Trainer.fit(..., event_logger=TrainingLogger)  → 训练 + JSONL 事件流
  6. 测试集评估 → ModelReportGenerator        → 模型卡片 JSON

为保证演示可在 CPU 几十秒内跑完，这里用稳态 MockLoader（noise=0，守恒恒等式
严格成立）并把 epochs/seq_len 收缩为 demo 规模；真实训练时这些来自配置与数据管线。

用法：
  .venv/Scripts/python.exe scripts/train_from_config.py
  .venv/Scripts/python.exe scripts/train_from_config.py cuda
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_from_config")

DEMO_EPOCHS = 30          # demo 用，覆盖配置里的 100
DEMO_SEQ_LEN = 32         # demo 用，覆盖配置里的 200
DEMO_SAMPLES = 1500


def run(device: str = "cpu", output_dir: str | None = None) -> bool:
    import torch

    from dsnnml.models.pinn_framework import PINNConfig, PINNConstraintFramework
    from dsnnml.tools.config_parser import ConfigParser
    from dsnnml.training.builder import (
        build_constraints,
        build_model,
        build_trainer_config,
    )
    from dsnnml.training.data import OUTPUT_VARIABLES, MockDataConfig, make_mock_loaders
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.report import ModelReportGenerator
    from dsnnml.training.trainer import Trainer

    root = Path(__file__).parent.parent
    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_from_config")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 1. 解析配置 ────────────────────────────────────────────
    logger.info(sep)
    logger.info("Step 1: ConfigParser 解析科目配置")
    logger.info(sep)
    parser = ConfigParser(root / "configs" / "shared_defaults.yaml")
    result = parser.parse(root / "configs" / "subjects" / "aero_performance.yaml")
    if not result.is_valid:
        for e in result.errors:
            logger.error(f"配置错误: {e}")
        return False
    for w in result.warnings:
        logger.warning(f"配置告警: {w}")
    cfg = result.config
    cfg.job_id = cfg.job_id or "demo-job-0001"
    cfg.training.checkpoint_dir = str(out / "checkpoints")
    logger.info(
        f"subject={cfg.subject_id} 架构={cfg.model.primary.architecture} "
        f"输入={[v.name for v in cfg.model.primary.input_spec.variables]} "
        f"输出={[v.name for v in cfg.model.primary.output_spec.variables]}"
    )

    # ── 2. 装配模型 + 约束 + 训练器配置 ────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: builder 装配模型 / 约束 / TrainerConfig")
    logger.info(sep)
    constraints, c_warns = build_constraints(cfg)
    for w in c_warns:
        logger.warning(f"约束装配: {w}")
    # demo：演示 SFC 守恒约束的效果，补一个 sfc_consistency（配置里默认未列）
    from dsnnml.models.pinn_framework import SFCConsistencyConstraint
    constraints.append(SFCConsistencyConstraint(F_idx=0, SFC_idx=1, Wf_idx=2,
                                                log_space=True))
    logger.info(f"约束: {[c.name for c in constraints]}")

    trainer_cfg = build_trainer_config(cfg, device=device)
    trainer_cfg.epochs = DEMO_EPOCHS
    trainer_cfg.log_every = 5
    trainer_cfg.early_stopping_patience = 12

    # ── 3. 数据 + 归一化统计量 → 重建模型 ──────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 稳态 MockLoader + 归一化统计量 → 重建模型")
    logger.info(sep)
    data_cfg = MockDataConfig(
        n_samples=DEMO_SAMPLES, seq_len=DEMO_SEQ_LEN, batch_size=64, noise=0.0,
    )
    train_loader, val_loader, test_loader = make_mock_loaders(data_cfg)

    torch.manual_seed(0)
    stats = build_model(cfg).compute_normalization_stats(train_loader)
    base_model = build_model(cfg, stats).to(device)
    logger.info(f"参数量: {sum(p.numel() for p in base_model.parameters()):,}")

    pinn = PINNConstraintFramework(
        base_model, constraints,
        config=PINNConfig(
            enabled=True, weight_strategy="fixed",
            fixed_weights={"data": 1.0, "mass_conservation": 1.0e-2,
                           "sfc_consistency": 10.0},
        ),
    ).to(device)

    import torch.nn as nn

    class NormalizedMSE(nn.Module):
        def __init__(self, mean, std):
            super().__init__()
            self.register_buffer("mean", mean.clone())
            self.register_buffer("std", std.clone())

        def forward(self, yp, yt):
            return nn.functional.mse_loss(
                (yp - self.mean) / self.std, (yt - self.mean) / self.std
            )

    norm_mse = NormalizedMSE(base_model.output_mean, base_model.output_std).to(device)

    # ── 4. 训练（带 JSONL 事件流）─────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 4: Trainer.fit + TrainingLogger（JSONL 事件流）")
    logger.info(sep)
    log_path = out / f"{cfg.job_id}.jsonl"
    trainer = Trainer(trainer_cfg)
    with TrainingLogger(log_path, job_id=cfg.job_id,
                        subject_id=cfg.subject_id) as event_log:
        train_result = trainer.fit(
            pinn, train_loader, val_loader,
            loss_fn=lambda m, x, y: m.compute_loss(x, y, data_criterion=norm_mse)[0],
            event_logger=event_log,
        )
    logger.info(f"训练事件流写入: {log_path}")
    logger.info(
        f"best epoch={train_result.best_epoch} "
        f"best val_loss={train_result.best_val_loss:.4e}"
    )

    # ── 5. 测试集评估 ──────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 5: 测试集评估")
    logger.info(sep)
    pinn.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(pinn(x.to(device)).cpu())
            targets.append(y)
    metrics = compute_metrics(torch.cat(preds), torch.cat(targets),
                              list(OUTPUT_VARIABLES))
    logger.info("\n" + metrics.summary())

    # ── 6. 模型卡片 ────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 6: ModelReportGenerator 生成模型卡片 JSON")
    logger.info(sep)
    gen = ModelReportGenerator()
    card = gen.generate(
        model=pinn,
        metrics=metrics,
        training_result=train_result,
        job_id=cfg.job_id,
        subject_id=cfg.subject_id,
        subject_name=cfg.subject_name,
        architecture=cfg.model.primary.architecture,
        input_variables=[v.name for v in cfg.model.primary.input_spec.variables],
        output_variables=[v.name for v in cfg.model.primary.output_spec.variables],
        hyperparams={
            "epochs": trainer_cfg.epochs, "lr": trainer_cfg.lr,
            "batch_size": data_cfg.batch_size, "seq_len": data_cfg.seq_len,
        },
        physics={
            "constraints": [c.name for c in constraints],
            "weight_strategy": pinn.config.weight_strategy,
        },
        artifacts={
            "checkpoint": train_result.best_checkpoint_path,
            "event_log": str(log_path),
        },
    )
    card_path = out / f"{cfg.job_id}_card.json"
    gen.save(card, card_path)
    logger.info(f"模型卡片写入: {card_path}")

    ok = log_path.exists() and card_path.exists() and metrics.r2 > 0.9
    logger.info("")
    logger.info(sep)
    if ok:
        logger.info(
            f"✓ 端到端链路打通: config→build→train→log→card, R²={metrics.r2:.4f}"
        )
    else:
        logger.info(f"✗ 链路未完整: R²={metrics.r2:.4f}")
    logger.info(sep)
    return ok


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
