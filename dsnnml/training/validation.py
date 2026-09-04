# dsnnml/training/validation.py
"""黑匣验证体系 —— 外插验证 + 虚拟试验点交叉验证（方案 6.4.4 / 6.4.5）。

两个**模型无关**的验证算具（输入 callable + 数据，出结构化报告），用于黑匣模型的泛化检收：

  · extrapolation_validation —— 外插验证（6.4.4 表6-20）：在训练范围外 ~10% 的工况上评估，
    性能下降应 < 阈值（标准 5%、承诺 3%）。判断模型外推是否优雅退化。
  · virtual_test_point_validation —— 虚拟试验点 k 折（6.4.5 表6-21）：用 80/60/40% 数据调校、
    其余验证，统计相对误差 < 3% 的点占比，应 ≥ 阈值（20%）。

相对误差按样本取「输出向量相对 L2」：‖ŷ−y‖ / ‖y‖（多输出友好）。纯 numpy/torch，不依赖具体模型。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


def _rel_error_per_sample(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """逐样本相对 L2 误差：‖ŷ−y‖ / ‖y‖（沿输出维），返回 (N,)。"""
    yp = y_pred.reshape(y_pred.shape[0], -1)
    yt = y_true.reshape(y_true.shape[0], -1)
    num = torch.linalg.norm(yp - yt, dim=-1)
    den = torch.linalg.norm(yt, dim=-1).clamp_min(eps)
    return num / den


def _r2(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    ss_res = (y_pred - y_true).pow(2).sum()
    ss_tot = (y_true - y_true.mean()).pow(2).sum().clamp_min(1e-12)
    return float(1 - ss_res / ss_tot)


# ──────────────────────────────────────────────────────────────────
# 外插验证（6.4.4）
# ──────────────────────────────────────────────────────────────────

@dataclass
class ExtrapolationReport:
    in_range_error: float          # 范围内相对误差均值
    out_range_error: float         # 范围外（外插）相对误差均值
    perf_drop: float               # 性能下降 = out − in（相对误差增量）
    in_range_r2: float
    out_range_r2: float
    threshold: float
    passed: bool                   # perf_drop < threshold

    def format(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (f"[外插验证 {flag}] 范围内 err={self.in_range_error:.4f}(R²={self.in_range_r2:.3f}) "
                f"→ 范围外 err={self.out_range_error:.4f}(R²={self.out_range_r2:.3f})  "
                f"性能下降={self.perf_drop:.4f}（阈值 {self.threshold}）")


def extrapolation_validation(
    predict: Callable[[torch.Tensor], torch.Tensor],
    X_in: torch.Tensor, y_in: torch.Tensor,
    X_out: torch.Tensor, y_out: torch.Tensor,
    *,
    threshold: float = 0.05,
) -> ExtrapolationReport:
    """对范围内/外（外插）两套数据评估，性能下降 = 范围外误差 − 范围内误差。

    predict: 已训练模型的预测函数 X→ŷ。X_out/y_out 取训练范围外 ~10% 的工况。
    """
    with torch.no_grad():
        yp_in = predict(X_in)
        yp_out = predict(X_out)
    e_in = float(_rel_error_per_sample(yp_in, y_in).mean())
    e_out = float(_rel_error_per_sample(yp_out, y_out).mean())
    drop = e_out - e_in
    return ExtrapolationReport(
        in_range_error=e_in, out_range_error=e_out, perf_drop=drop,
        in_range_r2=_r2(yp_in, y_in), out_range_r2=_r2(yp_out, y_out),
        threshold=threshold, passed=drop < threshold,
    )


# ──────────────────────────────────────────────────────────────────
# 虚拟试验点 k 折交叉验证（6.4.5）
# ──────────────────────────────────────────────────────────────────

@dataclass
class KFoldResult:
    ratio: float                   # 调校数据占比
    n_folds: int
    mean_pass_fraction: float      # 各折「相对误差<阈值的点占比」均值
    passed: bool                   # mean_pass_fraction ≥ pass_ratio

@dataclass
class VirtualTestReport:
    results: list[KFoldResult]
    err_threshold: float
    pass_ratio: float
    all_passed: bool

    def format(self) -> str:
        lines = [f"[虚拟试验点 k 折] 误差阈值<{self.err_threshold}，占比门槛≥{self.pass_ratio}"]
        for r in self.results:
            flag = "PASS" if r.passed else "FAIL"
            lines.append(f"  调校 {r.ratio:.0%}: 误差达标占比 {r.mean_pass_fraction:.2%}（{r.n_folds} 折）→ {flag}")
        return "\n".join(lines)


def virtual_test_point_validation(
    fit_predict: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    X: torch.Tensor, y: torch.Tensor,
    *,
    ratios: tuple[float, ...] = (0.8, 0.6, 0.4),
    n_folds: int = 10,
    err_threshold: float = 0.03,
    pass_ratio: float = 0.20,
    seed: int = 0,
) -> VirtualTestReport:
    """每个调校比例随机切分 n_folds 次，统计验证点相对误差<err_threshold 的占比。

    fit_predict: callable(X_train, y_train, X_val) → ŷ_val（每折重训）。
    """
    n = X.shape[0]
    gen = torch.Generator().manual_seed(seed)
    results: list[KFoldResult] = []
    for ratio in ratios:
        n_tr = max(1, int(round(n * ratio)))
        fold_fracs = []
        for _ in range(n_folds):
            perm = torch.randperm(n, generator=gen)
            tr, va = perm[:n_tr], perm[n_tr:]
            if va.numel() == 0:
                continue
            with torch.no_grad():
                yp = fit_predict(X[tr], y[tr], X[va])
            rel = _rel_error_per_sample(yp, y[va])
            fold_fracs.append(float((rel < err_threshold).float().mean()))
        mean_frac = float(np.mean(fold_fracs)) if fold_fracs else 0.0
        results.append(KFoldResult(
            ratio=ratio, n_folds=n_folds,
            mean_pass_fraction=mean_frac, passed=mean_frac >= pass_ratio,
        ))
    return VirtualTestReport(
        results=results, err_threshold=err_threshold,
        pass_ratio=pass_ratio, all_passed=all(r.passed for r in results),
    )
