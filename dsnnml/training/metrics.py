# dsnnml/training/metrics.py
"""
回归评估指标：R² / RMSE / MAE / MAPE / MaxError。

逐输出变量 + 汇总（macro 平均）。手算实现，避免为 4 个简单公式引入额外依赖；
后续如需与团队评估口径对齐可替换为 torchmetrics。

约定：preds / targets 形状任意，内部展平为 (N, D) 再逐列计算。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class MetricResult:
    # 汇总（各输出变量 macro 平均）
    r2: float
    rmse: float
    mape: float
    max_error: float
    mae: float = 0.0                        # 平均绝对误差（物理量纲）
    # 逐变量
    per_variable: dict[str, dict[str, float]] = field(default_factory=dict)

    def summary(self, indent: str = "  ") -> str:
        lines = [
            f"R²={self.r2:.4f}  RMSE={self.rmse:.4g}  MAE={self.mae:.4g}  "
            f"MAPE={self.mape*100:.2f}%  MaxErr={self.max_error:.4g}",
        ]
        for name, m in self.per_variable.items():
            lines.append(
                f"{indent}{name:<6} R²={m['r2']:.4f}  RMSE={m['rmse']:.4g}  "
                f"MAPE={m['mape']*100:.2f}%  MaxErr={m['max_error']:.4g}"
            )
        return "\n".join(lines)


def _flatten(t: torch.Tensor, d: int) -> torch.Tensor:
    return t.reshape(-1, d)


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    var_names: list[str] | None = None,
    eps: float = 1e-8,
) -> MetricResult:
    """
    preds / targets: (..., D)，物理量纲。
    R² 尺度无关，可直接在物理量纲上比较各变量。
    """
    assert preds.shape == targets.shape, f"形状不一致: {preds.shape} vs {targets.shape}"
    d = preds.shape[-1]
    p = _flatten(preds.detach().float(), d)
    t = _flatten(targets.detach().float(), d)

    if var_names is None:
        var_names = [f"out_{i}" for i in range(d)]

    per_var: dict[str, dict[str, float]] = {}
    r2s, rmses, maes, mapes, maxerrs = [], [], [], [], []

    for i, name in enumerate(var_names):
        pi, ti = p[:, i], t[:, i]
        err = pi - ti

        ss_res = torch.sum(err ** 2)
        ss_tot = torch.sum((ti - ti.mean()) ** 2)
        r2 = 1.0 - (ss_res / (ss_tot + eps)).item()

        rmse = torch.sqrt(torch.mean(err ** 2)).item()
        mae = torch.mean(torch.abs(err)).item()
        mape = torch.mean(torch.abs(err) / (torch.abs(ti) + eps)).item()
        max_err = torch.max(torch.abs(err)).item()

        per_var[name] = {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape, "max_error": max_err}
        r2s.append(r2)
        rmses.append(rmse)
        maes.append(mae)
        mapes.append(mape)
        maxerrs.append(max_err)

    n = len(var_names)
    return MetricResult(
        r2=sum(r2s) / n,
        rmse=sum(rmses) / n,
        mae=sum(maes) / n,
        mape=sum(mapes) / n,
        max_error=max(maxerrs),
        per_variable=per_var,
    )
