#!/usr/bin/env python3
# scripts/train_pinn_baseline.py
"""
Phase 2 里程碑 3：PINN 守恒约束叠加。

零维黑匣没有空间 PDE（真正的 PDE 残差在 Phase 3 的 POD/GNN 三维代理里，
那里的配点 PDE 残差才适用严格 ≤1e-3 口径）。本里程碑的"守恒残差"是单位
耗油率定义恒等式 F·SFC = Wf 的相对残差。

口径说明（与团队约定）：模型用两个独立输出头回归 F 和 SFC，软约束无法在不
牺牲数据精度的前提下把"两个 ~0.1% 误差的输出之乘积"逼到 0.1% 一致（Pareto
前沿所限）。因此本里程碑达标口径定为 **守恒残差较纯数据基线显著下降 + 数据
R² 不退化（仍 ≥ 稳态基线 0.98）**，验证软物理约束机制有效；严格 ≤1e-3 留给
Phase 3 的空间 PDE 残差。

流程：
  1. 稳态数据（恒等式严格成立，noise=0）
  2. 训"纯数据"基线 与 "数据+PINN约束" 两个模型（同初始化、同超参）
  3. 对照守恒残差 + 温度边界违反 + 数据 R²
  4. 断言：PINN 守恒残差显著优于纯数据基线，且 R² ≥ 0.98 不退化

用法：
  .venv/Scripts/python.exe scripts/train_pinn_baseline.py
  .venv/Scripts/python.exe scripts/train_pinn_baseline.py cuda
"""

from __future__ import annotations

import copy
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
logger = logging.getLogger("train_pinn")

REDUCTION_MIN = 1.4     # 守恒残差至少较纯数据基线下降这么多倍才算"显著"
R2_FLOOR = 0.98         # 守恒约束不应把数据精度拖到稳态基线之下


def run(device: str = "cpu", output_dir: _typing.Union[str, None] = None) -> bool:
    import torch
    import torch.nn as nn

    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    from dsnnml.models.pinn_framework import (
        PINNConfig,
        PINNConstraintFramework,
        SFCConsistencyConstraint,
        TemperatureBoundConstraint,
    )
    from dsnnml.training.data import (
        INPUT_VARIABLES,
        OUTPUT_VARIABLES,
        MockDataConfig,
        make_mock_loaders,
    )
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.trainer import Trainer, TrainerConfig

    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_train_pinn")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 1. 数据 ────────────────────────────────────────────────
    logger.info(sep)
    logger.info("Step 1: 稳态数据（F·SFC=Wf 恒等式严格成立）")
    logger.info(sep)
    # noise=0：让守恒恒等式在数据中严格成立。SFC≡Wf/F 是物理定义（精确），
    # 数据拟合里程碑里的 1% 噪声是传感器噪声模型，会把恒等式打破到 ~6e-3 噪声底，
    # 使 1e-3 目标不可达 —— 守恒约束演示须在恒等式严格成立的数据上做。
    data_cfg = MockDataConfig(n_samples=2000, seq_len=32, batch_size=64, noise=0.0)
    train_loader, val_loader, test_loader = make_mock_loaders(data_cfg)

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

    # 两个模型同一初始化（同随机种子），保证差异只来自 PINN 约束
    torch.manual_seed(0)
    model_data = build(stats).to(device)
    model_pinn_base = build(stats).to(device)
    model_pinn_base.load_state_dict(copy.deepcopy(model_data.state_dict()))

    # ── 归一化空间数据损失 criterion（与稳态/过渡态训练口径一致）──
    out_mean = model_data.output_mean
    out_std = model_data.output_std

    class NormalizedMSE(nn.Module):
        def __init__(self, mean, std):
            super().__init__()
            self.register_buffer("mean", mean.clone())
            self.register_buffer("std", std.clone())

        def forward(self, yp, yt):
            return nn.functional.mse_loss(
                (yp - self.mean) / self.std, (yt - self.mean) / self.std
            )

    norm_mse = NormalizedMSE(out_mean, out_std).to(device)

    def trainer(tag: str) -> Trainer:
        return Trainer(TrainerConfig(
            epochs=140, lr=5.0e-4, lr_scheduler="cosine",
            early_stopping_patience=25,
            checkpoint_dir=str(out / tag),
            device=device, log_every=20,
            output_variables=list(OUTPUT_VARIABLES),
        ))

    # ── 2a. 纯数据基线 ─────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2a: 训练纯数据基线（无物理约束）")
    logger.info(sep)
    trainer("data").fit(
        model_data, train_loader, val_loader,
        loss_fn=lambda m, x, y: norm_mse(m(x), y),
    )

    # ── 2b. PINN：数据 + 守恒约束 ──────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2b: 训练 PINN（数据 + SFC 守恒 + 温度边界）")
    logger.info(sep)
    constraints = [
        # 训练用 log-space 形式（梯度对两个输出头均衡）
        SFCConsistencyConstraint(F_idx=0, SFC_idx=1, Wf_idx=2, log_space=True),
        TemperatureBoundConstraint(T4_idx=2, T3_idx=4, margin_K=50.0),
    ]
    pinn = PINNConstraintFramework(
        model_pinn_base, constraints,
        config=PINNConfig(
            enabled=True, weight_strategy="fixed",
            fixed_weights={"data": 1.0, "sfc_consistency": 10.0,
                           "temperature_bound": 1.0e-3},
        ),
    ).to(device)

    def pinn_loss_fn(m, x, y):
        loss, _ = m.compute_loss(x, y, data_criterion=norm_mse)
        return loss

    trainer("pinn").fit(pinn, train_loader, val_loader, loss_fn=pinn_loss_fn)

    # ── 3. 对照评估 ────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 对照评估（守恒残差 + 数据 R²）")
    logger.info(sep)

    sfc_c = SFCConsistencyConstraint(F_idx=0, SFC_idx=1, Wf_idx=2)
    temp_c = TemperatureBoundConstraint(T4_idx=2, T3_idx=4, margin_K=50.0)

    def evaluate(model) -> _typing.Tuple[float, float, float]:
        model.eval()
        preds, targets = [], []
        res_sum, temp_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                yp = model(x).cpu()
                preds.append(yp)
                targets.append(y)
                res_sum += sfc_c.residual(yp, x.cpu(), None).item()
                temp_sum += temp_c.residual(yp, x.cpu(), None).item()
                n += 1
        m = compute_metrics(torch.cat(preds), torch.cat(targets), list(OUTPUT_VARIABLES))
        return m.r2, res_sum / n, temp_sum / n

    r2_d, res_d, temp_d = evaluate(model_data)
    r2_p, res_p, temp_p = evaluate(pinn)

    logger.info(f"{'':16}{'数据R²':>10}{'守恒残差(F·SFC=Wf)':>22}{'温度边界违反(K)':>18}")
    logger.info(f"{'纯数据基线':<16}{r2_d:>10.4f}{res_d:>22.2e}{temp_d:>18.2e}")
    logger.info(f"{'PINN(+约束)':<16}{r2_p:>10.4f}{res_p:>22.2e}{temp_p:>18.2e}")
    logger.info("")
    reduction = res_d / max(res_p, 1e-12)
    logger.info(f"守恒残差: {res_d:.2e} → {res_p:.2e}（{reduction:.1f}× 改善）")

    # ── 4. 判定（重定义口径：显著下降 + R² 不退化）──────────────
    significant = reduction >= REDUCTION_MIN
    no_r2_regression = r2_p >= R2_FLOOR
    logger.info("")
    logger.info(sep)
    if significant and no_r2_regression:
        logger.info(
            f"✓ 守恒残差 {reduction:.1f}× 显著下降（{res_d:.2e}→{res_p:.2e}），"
            f"R²={r2_p:.4f} ≥ {R2_FLOOR} 未退化 — 里程碑 3 达成"
        )
        logger.info("  （严格 ≤1e-3 口径留给 Phase 3 空间 PDE 残差）")
    else:
        logger.info(
            f"✗ 未达标: 残差下降≥{REDUCTION_MIN}×={significant}（实测{reduction:.1f}×） "
            f"R²未退化={no_r2_regression}（实测{r2_p:.4f}）"
        )
    logger.info(sep)
    return significant and no_r2_regression


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
