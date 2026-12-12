# dsnnml/training/metrics.py
"""
回归评估指标：R² / RMSE / MAE / MAPE / MaxError。

逐输出变量 + 汇总（macro 平均）。手算实现，避免为 4 个简单公式引入额外依赖；
后续如需与团队评估口径对齐可替换为 torchmetrics。

约定：preds / targets 形状任意，内部展平为 (N, D) 再逐列计算。
"""

from __future__ import annotations

import math
import typing as _typing
from dataclasses import dataclass, field

import torch

from dsnnml.training.metric_validity import build_validity, variable_evidence


@dataclass
class MetricResult:
    # 汇总（各输出变量 macro 平均）
    r2: float
    rmse: float
    mape: float
    max_error: float
    mae: float = 0.0                        # 平均绝对误差（物理量纲）
    # 逐变量
    per_variable: _typing.Dict[str, _typing.Dict[str, float]] = field(default_factory=dict)
    # Evaluation-only sidecar; deliberately excluded from checkpoint_values().
    metric_validity: dict = field(default_factory=dict, compare=False)

    def checkpoint_values(self) -> dict:
        """Keep the established numeric recovery payload exactly unchanged."""
        return {name: getattr(self, name) for name in ("r2", "rmse", "mape", "max_error", "mae", "per_variable")}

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


def r2_from_sums(ss_res: float, ss_tot: float, count: int) -> float:
    """No unit-dependent floor. Undefined cases use an explicit finite policy.

    Fewer than two observations: 0. Constant targets: 1 for exact predictions,
    otherwise 0. These fallback values are diagnostics, not defined R² scores.
    """
    if count < 1 or not all(math.isfinite(x) and x >= 0 for x in (ss_res, ss_tot)):
        raise ValueError("R2 requires finite nonnegative sums and nonempty observations")
    if count < 2:
        value = 0.0
    elif ss_tot == 0:
        value = 1.0 if ss_res == 0 else 0.0
    else:
        value = 1.0 - ss_res / ss_tot
    if not math.isfinite(value):
        raise ValueError("R2 exceeds finite float64 range")
    return value


def relative_absolute_error(preds: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8):
    """Use exact nonzero targets; eps is only a declared exact-zero fallback."""
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("zero-target fallback must be finite and positive")
    p, t = preds.double(), targets.double()
    denominator = torch.where(t == 0, torch.full_like(t, eps), t.abs())
    return (p - t).abs() / denominator


def scalar_r2(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """R² of a single flattened observable (also supports complex responses)."""
    dtype = torch.complex128 if preds.is_complex() or targets.is_complex() else torch.float64
    p, t = preds.detach().to(dtype), targets.detach().to(dtype)
    if p.shape != t.shape or not t.numel() or not torch.isfinite(p).all() or not torch.isfinite(t).all():
        raise ValueError("R2 requires equal finite nonempty tensors")
    return r2_from_sums(float((p - t).abs().square().sum()),
                        float((t - t.mean()).abs().square().sum()), t.numel())


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    var_names: _typing.Union[_typing.List[str], None] = None,
    eps: float = 1e-8,
) -> MetricResult:
    """
    preds / targets: (..., D)，物理量纲。
    R² 尺度无关，可直接在物理量纲上比较各变量。
    """
    if (preds.shape != targets.shape or preds.ndim < 1 or not preds.numel()
            or preds.is_complex() or targets.is_complex()
            or not torch.isfinite(preds).all() or not torch.isfinite(targets).all()):
        raise ValueError("metrics require equal finite nonempty real tensors")
    d = preds.shape[-1]
    p = _flatten(preds.detach().double(), d)
    t = _flatten(targets.detach().double(), d)

    if var_names is None:
        var_names = [f"out_{i}" for i in range(d)]
    if (len(var_names) != d or any(not isinstance(n, str) or not n.strip() for n in var_names)
            or len(set(var_names)) != d):
        raise ValueError("var_names must contain one distinct nonblank name per output")

    per_var: _typing.Dict[str, _typing.Dict[str, float]] = {}
    evidence = {}
    r2s, rmses, maes, mapes, maxerrs = [], [], [], [], []

    for i, name in enumerate(var_names):
        pi, ti = p[:, i], t[:, i]
        err = pi - ti

        ss_res = torch.sum(err ** 2)
        ss_tot = torch.sum((ti - ti.mean()) ** 2)
        r2 = r2_from_sums(float(ss_res), float(ss_tot), ti.numel())

        rmse = torch.sqrt(torch.mean(err ** 2)).item()
        mae = torch.mean(torch.abs(err)).item()
        mape = relative_absolute_error(pi, ti, eps).mean().item()
        max_err = torch.max(torch.abs(err)).item()
        if not all(math.isfinite(v) for v in (r2, rmse, mae, mape, max_err)):
            raise ValueError("metrics exceed finite float64 range")

        per_var[name] = {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape, "max_error": max_err}
        evidence[name] = variable_evidence(ti.numel(), int((ti == 0).sum()),
                                           bool((ti == ti[0]).all()), bool(ss_tot > 0))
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
        metric_validity=build_validity(evidence),
    )
