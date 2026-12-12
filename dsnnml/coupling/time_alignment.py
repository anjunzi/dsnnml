# dsnnml/coupling/time_alignment.py
"""多速率时间对齐 —— Akima 样条插值 + 守恒量三级残差处理（方案 6.3.1.3）。

三类异构模型步长不同（高频 0.1ms / 中频 1ms / 低频 10ms），仿真总线交换数据时需把信号在
不同时间网格间重采样。采用 Akima 样条；不承诺任意输入均保单调或无过冲。

对齐后守恒量（如时间积分 ∫y dt = 窗口内总输运量）可能漂移，按三级策略修正：
    R_cons = |Q_interp − Q_expected| / |Q_expected|
    · R < tol_direct(0.1%)         直接使用
    · tol_direct ≤ R < tol_scale(1%)  比例缩放 y·(Q_expected/Q_interp) 拉回守恒
    · R ≥ tol_scale(1%)           置「需重算」（交编排层从降阶切全阶重算该时间步）

时间对齐属仿真总线侧（平台对接），本库提供算法 + 守恒契约。Akima 用 scipy 实现。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from scipy.interpolate import Akima1DInterpolator


@dataclass
class TimeAlignConfig:
    tol_direct: float = 1e-3     # <0.1% 直接用
    tol_scale: float = 1e-2      # 0.1%~1% 比例缩放；≥1% 触发重算


class AlignResult(NamedTuple):
    values: torch.Tensor         # 对齐（+守恒修正）后的值
    cons_residual: float         # 守恒残差 R_cons（修正前）
    action: str                  # "direct" | "scaled" | "recompute"


class AkimaTimeAligner:
    """Akima 样条多速率时间对齐 + 守恒量三级残差处理。"""

    def __init__(self, config: _typing.Union[TimeAlignConfig, None] = None):
        self.config = config or TimeAlignConfig()
        if not (
            np.isfinite(self.config.tol_direct)
            and np.isfinite(self.config.tol_scale)
            and 0 < self.config.tol_direct <= self.config.tol_scale
        ):
            raise ValueError("require 0 < tol_direct <= tol_scale, both finite")

    # ── 纯插值（无守恒修正）────────────────────────────────────
    def align(self, t_src: torch.Tensor, y_src: torch.Tensor, t_dst: torch.Tensor) -> torch.Tensor:
        """把 y_src（定义在 t_src）Akima 插值到 t_dst。

        y_src: (T_src,) 或 (T_src, D) 多通道；t_src 须严格递增。返回 (T_dst[,D])。
        t_dst 超出 t_src 范围的点被夹到端点（避免外插发散）。
        """
        if t_src.ndim != 1 or t_src.numel() < 3 or t_dst.ndim != 1 or not t_dst.numel():
            raise ValueError("require at least 3 source times and a nonempty destination vector")
        if y_src.ndim not in (1, 2) or y_src.shape[0] != t_src.numel():
            raise ValueError("y_src must have shape (T,) or (T,D)")
        if not y_src.is_floating_point():
            raise ValueError("y_src must be floating point")
        if not all(bool(torch.isfinite(v).all()) for v in (t_src, y_src, t_dst)):
            raise ValueError("time alignment inputs must be finite")
        ts = t_src.detach().cpu().numpy().astype(np.float64)
        if np.any(np.diff(ts) <= 0):
            raise ValueError("t_src 须严格递增")
        td = t_dst.detach().cpu().numpy().astype(np.float64)
        td = np.clip(td, ts[0], ts[-1])
        y = y_src.detach().cpu().numpy().astype(np.float64)
        single = y.ndim == 1
        Y = y[:, None] if single else y
        out = np.empty((td.shape[0], Y.shape[1]), dtype=np.float64)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for c in range(Y.shape[1]):
                    out[:, c] = Akima1DInterpolator(ts, Y[:, c])(td)
        except (ValueError, FloatingPointError) as exc:
            raise ArithmeticError("Akima interpolation is numerically degenerate; check time/value scales") from exc
        if not np.isfinite(out).all():
            raise ArithmeticError("Akima interpolation produced non-finite values")
        res = torch.from_numpy(out[:, 0] if single else out).to(y_src)
        return res

    # ── 守恒量（时间积分）─────────────────────────────────────
    @staticmethod
    def _integral(t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """梯形积分 ∫y dt（沿时间维），多通道返回 (D,) 或标量。"""
        return torch.trapz(y, t, dim=0)

    # ── 对齐 + 守恒三级处理 ────────────────────────────────────
    def align_conservative(
        self, t_src: torch.Tensor, y_src: torch.Tensor, t_dst: torch.Tensor
    ) -> AlignResult:
        """Akima 对齐后，按时间积分守恒量做三级残差处理。"""
        y_dst = self.align(t_src, y_src, t_dst)
        if t_dst.numel() < 2 or not bool((torch.diff(t_dst) > 0).all()):
            raise ValueError("t_dst must be strictly increasing with at least 2 points")
        if float(t_src[0]) != float(t_dst[0]) or float(t_src[-1]) != float(t_dst[-1]):
            raise ValueError("conservative alignment requires identical time-window endpoints")
        q_src = self._integral(t_src.to(y_src), y_src)
        q_dst = self._integral(t_dst.to(y_dst), y_dst)
        eps = 1e-12
        residuals = torch.abs(q_dst - q_src) / (torch.abs(q_src) + eps)
        r = float(residuals.max())

        if r < self.config.tol_direct:
            return AlignResult(values=y_dst, cons_residual=r, action="direct")
        needs_correction = residuals >= self.config.tol_direct
        cannot_scale = needs_correction & (q_dst.abs() <= eps)
        if r < self.config.tol_scale and not bool(cannot_scale.any()):
            # Preserve already-conserved channels, including zero integrals.
            # Select a safe denominator before dividing: torch.where evaluates both branches.
            denominator = torch.where(needs_correction, q_dst, torch.ones_like(q_dst))
            scale = torch.where(needs_correction, q_src / denominator, torch.ones_like(q_src))
            return AlignResult(values=y_dst * scale, cons_residual=r, action="scaled")
        return AlignResult(values=y_dst, cons_residual=r, action="recompute")
