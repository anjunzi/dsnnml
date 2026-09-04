#!/usr/bin/env python3
# scripts/train_from_parquet.py
"""
Phase 2 里程碑 4：真实数据接入端到端检收（用合成 Parquet 代替后端数据）。

真实试验 Parquet 尚由后端交付，本脚本自造一段**连续时序轨迹** Parquet（逐行物理量，
含阶跃工况 + 一阶惯性弛豫），走通与真实数据完全一致的链路：

  生成 Parquet（模拟后端落盘）
    → ConfigParser 解析科目配置（覆写 reader.source_path 指向该 Parquet）
    → builder.build_parquet_config → make_parquet_loaders（先切分再滑窗，防泄露）
    → builder.build_model + 归一化统计量
    → Trainer.fit + TrainingLogger（JSONL 事件流）
    → 测试集评估 → ModelReportGenerator 模型卡片

真实数据到位后，仅需把 source_path 指向真实 Parquet 目录、移除合成步骤即可。

用法：
  .venv/Scripts/python.exe scripts/train_from_parquet.py
  .venv/Scripts/python.exe scripts/train_from_parquet.py cuda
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
logger = logging.getLogger("train_from_parquet")

DEMO_SEQ_LEN = 32
DEMO_STRIDE = 8
DEMO_EPOCHS = 50
ROWS = 8000          # 连续轨迹总行数
# 本脚本目的是检收"真实数据链路是否打通"，非精度达标（达标见各里程碑脚本）；
# 故判据是「链路产物齐全 + 模型确实在学（R² 明显为正）」，门槛设为 0.8。
R2_LINK_FLOOR = 0.8


def _synth_parquet(path: Path, rows: int, n_segments: int = 50, seed: int = 3) -> Path:
    """造一段连续时序轨迹并写为 Parquet（委托包内共享实现，避免重复）。"""
    from dsnnml.training.data import synth_trajectory_parquet

    return synth_trajectory_parquet(path, rows, n_segments=n_segments, seed=seed)


def run(device: str = "cpu", output_dir: str | None = None) -> bool:
    import torch
    import torch.nn as nn

    from dsnnml.tools.config_parser import ConfigParser
    from dsnnml.training.builder import (
        build_model,
        build_parquet_config,
        build_trainer_config,
    )
    from dsnnml.training.data import OUTPUT_VARIABLES
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.parquet_data import make_parquet_loaders
    from dsnnml.training.report import ModelReportGenerator
    from dsnnml.training.trainer import Trainer

    root = Path(__file__).parent.parent
    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_from_parquet")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 0. 造合成 Parquet（模拟后端落盘）────────────────────────
    logger.info(sep)
    logger.info("Step 0: 生成合成 Parquet（连续轨迹，模拟后端交付的真实数据）")
    logger.info(sep)
    pq = _synth_parquet(out / "raw" / "run_0001.parquet", ROWS)
    logger.info(f"写入: {pq}（{ROWS} 行连续时序）")

    # ── 1. 解析配置 + 覆写数据源 ───────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 1: ConfigParser 解析 + 覆写 reader.source_path / windower")
    logger.info(sep)
    parser = ConfigParser(root / "configs" / "shared_defaults.yaml")
    result = parser.parse(root / "configs" / "subjects" / "aero_performance.yaml")
    if not result.is_valid:
        for e in result.errors:
            logger.error(f"配置错误: {e}")
        return False
    cfg = result.config
    cfg.job_id = cfg.job_id or "demo-parquet-0001"
    cfg.data_pipeline.reader.source_path = str(pq)       # 指向合成数据
    cfg.data_pipeline.windower.seq_len = DEMO_SEQ_LEN    # demo 规模
    cfg.data_pipeline.windower.stride = DEMO_STRIDE
    cfg.model.primary.config["seq_len"] = DEMO_SEQ_LEN
    cfg.training.checkpoint_dir = str(out / "checkpoints")

    # ── 2. 装配数据加载器（真实数据路径）──────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: build_parquet_config → make_parquet_loaders（防泄露切窗）")
    logger.info(sep)
    pq_cfg = build_parquet_config(cfg)
    train_loader, val_loader, test_loader = make_parquet_loaders(pq_cfg)

    # ── 3. 建模 + 归一化统计量 ─────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: build_model + 归一化统计量 → 重建模型")
    logger.info(sep)
    torch.manual_seed(0)
    stats = build_model(cfg).compute_normalization_stats(train_loader)
    model = build_model(cfg, stats).to(device)
    logger.info(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    out_mean, out_std = model.output_mean, model.output_std

    def norm_mse(m, x, y):
        yp = m(x.to(device))
        yt = y.to(device)
        return nn.functional.mse_loss(
            (yp - out_mean) / out_std, (yt - out_mean) / out_std
        )

    # ── 4. 训练（带 JSONL 事件流）─────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 4: Trainer.fit + TrainingLogger")
    logger.info(sep)
    trainer_cfg = build_trainer_config(cfg, device=device)
    trainer_cfg.epochs = DEMO_EPOCHS
    trainer_cfg.log_every = 5
    trainer_cfg.early_stopping_patience = 12
    log_path = out / f"{cfg.job_id}.jsonl"
    with TrainingLogger(log_path, job_id=cfg.job_id,
                        subject_id=cfg.subject_id) as event_log:
        train_result = Trainer(trainer_cfg).fit(
            model, train_loader, val_loader,
            loss_fn=norm_mse, event_logger=event_log,
        )
    logger.info(f"事件流: {log_path}")
    logger.info(
        f"best epoch={train_result.best_epoch} "
        f"best val_loss={train_result.best_val_loss:.4e}"
    )

    # ── 5. 测试集评估 ──────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 5: 测试集评估")
    logger.info(sep)
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            preds.append(model(x.to(device)).cpu())
            targets.append(y)
    metrics = compute_metrics(torch.cat(preds), torch.cat(targets),
                              list(OUTPUT_VARIABLES))
    logger.info("\n" + metrics.summary())

    # ── 6. 模型卡片 ────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 6: ModelReportGenerator 模型卡片")
    logger.info(sep)
    gen = ModelReportGenerator()
    card = gen.generate(
        model=model, metrics=metrics, training_result=train_result,
        job_id=cfg.job_id, subject_id=cfg.subject_id,
        subject_name=cfg.subject_name,
        architecture=cfg.model.primary.architecture,
        input_variables=[v.name for v in cfg.model.primary.input_spec.variables],
        output_variables=[v.name for v in cfg.model.primary.output_spec.variables],
        hyperparams={
            "epochs": trainer_cfg.epochs, "lr": trainer_cfg.lr,
            "batch_size": pq_cfg.batch_size, "seq_len": pq_cfg.seq_len,
            "stride": pq_cfg.stride,
        },
        artifacts={
            "data_source": str(pq), "checkpoint": train_result.best_checkpoint_path,
            "event_log": str(log_path),
        },
        extra={"data_loader": "ParquetLoader"},
    )
    card_path = out / f"{cfg.job_id}_card.json"
    gen.save(card, card_path)
    logger.info(f"模型卡片: {card_path}")

    artifacts_ok = log_path.exists() and card_path.exists()
    ok = artifacts_ok and metrics.r2 > R2_LINK_FLOOR
    logger.info("")
    logger.info(sep)
    if ok:
        logger.info(
            f"✓ 真实数据链路打通: parquet→build→train→log→card, R²={metrics.r2:.4f}"
            f"（链路检收，非精度达标）"
        )
    else:
        logger.info(
            f"✗ 链路检收未过: 产物齐全={artifacts_ok} "
            f"R²={metrics.r2:.4f}（门槛 {R2_LINK_FLOOR}）"
        )
    logger.info(sep)
    return ok


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
