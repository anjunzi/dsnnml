# dsnnml/coupling/conservation_filter.py
"""界面物理约束滤波 —— 高低维接口（IF-01/IF-02）守恒校正（方案 6.3.1.1 表6-12）。

降阶代理升维出的面矩阵在传给下游（发动机入口/抽气管路）前，必须满足守恒律，否则误差
随耦合迭代累积。本组件按表6-12 的「触发条件 → 处理动作」对界面量做最小校正：

  守恒律       方法        触发条件        处理动作（本实现）
  ─────────────────────────────────────────────────────────────────────────────
  质量守恒     比例修正    R_mass>0.1%     面矩阵各节点流量按比例缩放至面积加权总流量=目标
  能量守恒     加权平均    R_energy>0.5%   总焓场整体平移，使质量加权平均焓=目标（拉平）
  质量(IF-02)  残差重分配  R_mass>0.1%     总流量残差按抽气比例重分配到各口
  下限约束     用户给定    field<lower    逐点截断；下限必须与被校正量同单位
  热力一致性   气动校验    Ma 偏差>2%      置「需重算」标志（交编排层触发前室代理重算当前步）

面积权重 a_i（∝ 环带面积）由调用方提供。各方法**纯张量运算、可批**；阈值门控返回是否触发，
便于编排层记录。滤波属耦合总线侧关切（平台对接），本库提供算法 + 守恒契约。
"""

from __future__ import annotations

import math
import typing as _typing
from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass
class ConservationFilterConfig:
    mass_tol: float = 1e-3       # R_mass 触发阈值（0.1%）
    energy_tol: float = 5e-3     # R_energy 触发阈值（0.5%）
    mach_tol: float = 2e-2       # Ma 偏差触发阈值（2%）
    eps: float = 1e-12


class FilterResult(NamedTuple):
    """滤波诊断：各守恒残差（校正前/后）与触发标志。"""
    mass_residual_before: float
    mass_residual_after: float
    energy_residual_before: float
    energy_residual_after: float
    mass_corrected: bool
    energy_corrected: bool
    monotonicity_clipped: int


def _rel(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    return (a - b).abs() / (b.abs() + eps)


class ConservationFilter:
    """界面守恒滤波器（area_weights 给定，按表6-12 校正界面量）。"""

    def __init__(self, area_weights: torch.Tensor, config: _typing.Union[ConservationFilterConfig, None] = None):
        a = area_weights.flatten()
        if not a.is_floating_point():
            a = a.float()
        if not a.numel() or not torch.isfinite(a).all() or (a <= 0).any():
            raise ValueError("area_weights must be finite and positive")
        self.area = a / a.sum()                        # 归一化面积权重 (N,)
        self.config = config or ConservationFilterConfig()
        for name in ("mass_tol", "energy_tol", "mach_tol", "eps"):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    # ── 质量守恒：比例修正（IF-01）──────────────────────────────
    def mass_proportional(
        self, flux: torch.Tensor, target_mass: torch.Tensor
    ) -> _typing.Tuple[torch.Tensor, torch.Tensor, bool]:
        """归一化面积加权平均通量缩放到 target_mass；两者同单位。

        flux: (...,N)，target_mass: (...) 标量。历史 Python 接口保持归一化语义；
        HTTP operations 层负责实际面积与目标总流量之间的换算。

        返回 (corrected_flux, R_mass_before, fired)。R≤阈值时原样返回（不动）。
        """
        a = self.area.to(flux)
        total = (flux * a).sum(dim=-1)                    # (...)
        r_before = _rel(total, target_mass, self.config.eps)
        if not torch.isfinite(flux).all() or not torch.isfinite(target_mass).all():
            raise ValueError("mass inputs must be finite")
        if (flux < 0).any() or (target_mass < 0).any():
            raise ValueError("negative mass flow is unsupported")
        mask = (r_before > self.config.mass_tol) & (total > self.config.eps)
        fired = bool(mask.any())
        if not fired:
            return flux, r_before, False
        scale = (target_mass / total.clamp_min(self.config.eps)).unsqueeze(-1)
        return torch.where(mask.unsqueeze(-1), flux * scale, flux), r_before, True

    # ── 能量守恒：加权平均拉平（IF-01）─────────────────────────
    def energy_weighted(
        self, enthalpy: torch.Tensor, mass_flux: torch.Tensor, target_enthalpy: torch.Tensor
    ) -> _typing.Tuple[torch.Tensor, torch.Tensor, bool]:
        """质量加权平均焓整体平移到 target_enthalpy。enthalpy/mass_flux: (...,N)。

        返回 (corrected_enthalpy, R_energy_before, fired)。
        """
        a = self.area.to(enthalpy)
        w = a * mass_flux                                 # 质量权重 (...,N)
        wsum = w.sum(dim=-1)
        # A small positive weight sum is not zero. Clamping it changes the mean.
        denominator = torch.where(wsum > 0, wsum, torch.ones_like(wsum))
        mean_h = ((w / denominator.unsqueeze(-1)) * enthalpy).sum(dim=-1)
        r_before = _rel(mean_h, target_enthalpy, self.config.eps)
        mask = (r_before > self.config.energy_tol) & (wsum > 0)
        fired = bool(mask.any())
        if not fired:
            return enthalpy, r_before, False
        shift = (target_enthalpy - mean_h).unsqueeze(-1)  # 整体平移
        return torch.where(mask.unsqueeze(-1), enthalpy + shift, enthalpy), r_before, True

    # ── 质量守恒：残差重分配（IF-02 抽气）──────────────────────
    def residual_redistribute(
        self, flux: torch.Tensor, target_total: torch.Tensor, bleed_ratio: torch.Tensor
    ) -> torch.Tensor:
        """总流量残差 δ=target−Σflux 按 bleed_ratio 重分配。flux/bleed_ratio: (...,N)。

        bleed_ratio 在 N 上和为 1。校正后 Σflux'=target_total（不走面积加权，直接计数和）。
        """
        if not torch.isfinite(bleed_ratio).all() or (bleed_ratio < 0).any():
            raise ValueError("bleed_ratio must be finite and nonnegative")
        if (bleed_ratio.sum(dim=-1) <= self.config.eps).any():
            raise ValueError("bleed_ratio sum must be positive")
        br = bleed_ratio / bleed_ratio.sum(dim=-1, keepdim=True)
        delta = (target_total - flux.sum(dim=-1)).unsqueeze(-1)
        return flux + delta * br

    # ── 用户指定的同单位下限截断 ─────────────────────────────
    def enforce_monotonic(
        self, field: torch.Tensor, lower_ref: torch.Tensor
    ) -> _typing.Tuple[torch.Tensor, int]:
        """逐点强制 field ≥ lower_ref；两者须同单位。返回 (clamped, n_clipped)。"""
        n_clipped = int((field < lower_ref).sum())
        return torch.maximum(field, lower_ref), n_clipped

    # ── 热力一致性：Ma 校验 → 需重算标志 ───────────────────────
    def needs_recompute(self, mach_pred: torch.Tensor, mach_ref: torch.Tensor) -> bool:
        """Ma 偏差超阈值 → True（交编排层触发当前时间步重算）。"""
        return bool((_rel(mach_pred, mach_ref, self.config.eps) > self.config.mach_tol).any())

    # ── IF-01 全流程（质量→能量→单调性）────────────────────────
    def apply_if01(
        self,
        flux: torch.Tensor,
        enthalpy: torch.Tensor,
        target_mass: torch.Tensor,
        target_enthalpy: torch.Tensor,
        t_in_ref: _typing.Union[torch.Tensor, None] = None,
    ) -> _typing.Tuple[torch.Tensor, torch.Tensor, FilterResult]:
        """IF-01 面矩阵守恒校正：质量比例修正 → 能量加权拉平 →（可选）单调性截断。

        返回最终输出的真实残差；零流量或下限冲突时不保证达到阈值。
        t_in_ref 是保留的旧参数名，实际作用于焓，必须传同单位的焓下限，不得传温度。
        """
        flux_c, r_m_before, m_fired = self.mass_proportional(flux, target_mass)
        enth_c, r_e_before, e_fired = self.energy_weighted(enthalpy, flux_c, target_enthalpy)

        n_clipped = 0
        if t_in_ref is not None:
            enth_c, n_clipped = self.enforce_monotonic(enth_c, t_in_ref)

        a = self.area.to(flux_c)
        r_m_after = _rel((flux_c * a).sum(dim=-1), target_mass, self.config.eps).max().item()
        w = a * flux_c
        wsum = w.sum(dim=-1)
        denominator = torch.where(wsum > 0, wsum, torch.ones_like(wsum))
        mean_h_after = ((w / denominator.unsqueeze(-1)) * enth_c).sum(dim=-1)
        r_e_after = _rel(mean_h_after, target_enthalpy, self.config.eps).max().item()

        result = FilterResult(
            mass_residual_before=float(r_m_before.max()),
            mass_residual_after=r_m_after,
            energy_residual_before=float(r_e_before.max()),
            energy_residual_after=r_e_after,
            mass_corrected=m_fired, energy_corrected=e_fired,
            monotonicity_clipped=n_clipped,
        )
        return flux_c, enth_c, result
