# dsnnml/models/reduction/dmd.py
"""DMD（动态模态分解）—— 非定常流动演化的降阶分析（方案 6.3.3.4）。

POD 抓「能量最优的空间模态」，DMD 抓「时空动态模态」：通过 Koopman 算子线性逼近，从快照
序列中提取一组**带固有频率与增长率**的模态，特别适合前室/试验舱的非定常流动演化分析
（绑定科目：高低温起动联合 POD、推力瞬变辅助）。是降阶方法族的**补充方法**。

五步推导（方案 6.3.3.4，exact DMD, Tu et al. 2014）：
  X  = [u(t₁)…u(t_{N-1})] ,  X' = [u(t₂)…u(t_N)]            （错位一拍的快照对）
  X  ≈ Uᵣ·Sᵣ·Vᵣᵀ                                            （r 阶截断 SVD）
  Ã  = Uᵣᵀ·X'·Vᵣ·Sᵣ⁻¹                                       （Koopman 在 POD 子空间的投影）
  Ã·W = W·Λ                                                  （特征分解：Λ 对应离散动态特征值）
  Φ  = X'·Vᵣ·Sᵣ⁻¹·W                                         （时空 DMD 模态）
连续特征值 ω = ln(Λ)/Δt → 频率 f = Im(ω)/2π、增长率 Re(ω)；
模态幅值 b = Φ⁺·u(t₁)；预测/重构 u(t_k) = Φ·diag(Λ^k)·b（取实部）。

DMD 是**离线分析/降阶预测**工具（非 FMU 实时在线路径），故内部用复数运算。
两段式：离线 fit(snapshots) 求 Φ/Λ/ω/b（buffer）；在线 predict(n)/reconstruct() 重放线性演化。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn

from ._common import resolve_rank_by_energy


@dataclass
class DMDConfig:
    field_dim: int                           # 全场自由度 D
    n_modes: int                             # DMD 模态数 r
    dt: float = 1.0                          # 采样时间步（频率/增长率换算用）
    field_variables: _typing.List[str] = field(default_factory=list)


class DMDFitReport(NamedTuple):
    """fit 诊断：频率/增长率/重构精度，便于写入模型卡片与达标判定。"""
    field_dim: int
    n_modes: int
    n_snapshots: int
    energy_captured: float                   # 截断 SVD 保留能量占比
    frequencies: _typing.List[float]                 # 各模态频率 Im(ω)/2π
    growth_rates: _typing.List[float]                # 各模态增长率 Re(ω)
    reconstruction_mape: float               # 训练区间重构 MAPE（%）


class DMDReducer(nn.Module):
    """动态模态分解降阶器（离线分析 + 线性演化预测）。

    buffer（复数）：
      modes        (D, r)   时空 DMD 模态 Φ
      eigenvalues  (r,)     离散特征值 Λ
      omega        (r,)     连续特征值 ln(Λ)/Δt
      amplitudes   (r,)     模态幅值 b = Φ⁺ u(t₁)
    buffer（实数）：dt
    """

    def __init__(self, config: DMDConfig):
        super().__init__()
        self.config = config
        D, r = config.field_dim, config.n_modes
        self.register_buffer("modes", torch.zeros(D, r, dtype=torch.cfloat))
        self.register_buffer("eigenvalues", torch.zeros(r, dtype=torch.cfloat))
        self.register_buffer("omega", torch.zeros(r, dtype=torch.cfloat))
        self.register_buffer("amplitudes", torch.zeros(r, dtype=torch.cfloat))
        self.register_buffer("dt", torch.tensor(float(config.dt)))

    # ── 离线拟合 ─────────────────────────────────────────────────
    @classmethod
    def fit(
        cls,
        snapshots: torch.Tensor,
        *,
        n_modes: _typing.Union[int, None] = None,
        energy_threshold: float = 0.99,
        dt: float = 1.0,
        field_variables: _typing.Union[_typing.List[str], None] = None,
    ) -> _typing.Tuple[DMDReducer, DMDFitReport]:
        """对时序快照做 DMD。snapshots: (N, D)，N 个时刻（按时间升序）的全场。"""
        if snapshots.dim() != 2:
            raise ValueError("snapshots 必须是 (N, D) 二维")
        N, D = snapshots.shape
        if N < 3:
            raise ValueError(f"DMD 至少需要 3 个时刻，得到 {N}")
        snaps = snapshots.float()

        X = snaps[:-1].t()                                  # (D, N-1)
        X2 = snaps[1:].t()                                  # (D, N-1)
        U, S, Vh = torch.linalg.svd(X, full_matrices=False)  # U(D,k) S(k) Vh(k,N-1)
        r = resolve_rank_by_energy(S, n_modes, energy_threshold)
        energy = float((S[:r] ** 2).sum() / (S**2).sum())

        Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r, :].t()         # (D,r),(r,),(N-1,r)
        Sr_inv = torch.diag(1.0 / Sr)
        Atilde = Ur.t() @ X2 @ Vr @ Sr_inv                  # (r,r) 实
        eigvals, W = torch.linalg.eig(Atilde)               # Λ(r) cplx, W(r,r) cplx

        # 模态 Φ = X' Vr Sr⁻¹ W（实部分先转复数再乘 W）
        base = (X2 @ Vr @ Sr_inv).to(torch.cfloat)          # (D,r) cplx
        Phi = base @ W                                       # (D,r) cplx
        omega = torch.log(eigvals) / float(dt)              # 连续特征值
        # 幅值 b = Φ⁺ u(t₁)
        x0 = snaps[0].to(torch.cfloat)
        b = torch.linalg.pinv(Phi) @ x0                     # (r,) cplx

        cfg = DMDConfig(field_dim=D, n_modes=r, dt=dt,
                        field_variables=field_variables or [])
        model = cls(cfg)
        with torch.no_grad():
            model.modes.copy_(Phi)
            model.eigenvalues.copy_(eigvals)
            model.omega.copy_(omega)
            model.amplitudes.copy_(b)
            model.dt.copy_(torch.tensor(float(dt)))

        recon = model.reconstruct(N)
        mask = snaps.abs() > 1e-6
        mape = float(((recon - snaps).abs()[mask] / snaps.abs()[mask]).mean() * 100) \
            if mask.any() else float("nan")

        freqs = (model.omega.imag / (2 * torch.pi)).tolist()
        growth = model.omega.real.tolist()
        report = DMDFitReport(
            field_dim=D, n_modes=r, n_snapshots=N, energy_captured=energy,
            frequencies=freqs, growth_rates=growth, reconstruction_mape=mape,
        )
        return model, report

    # ── 在线：线性演化预测 / 重构 ─────────────────────────────────
    def predict(self, n_steps: int) -> torch.Tensor:
        """从 t₁ 起预报 n_steps 拍：u(t_k)=Φ·diag(Λ^k)·b，返回实部 (n_steps, D)。"""
        if n_steps <= 0:
            raise ValueError("n_steps 必须为正")
        k = torch.arange(n_steps, dtype=torch.float32).to(torch.cfloat)  # (T,) 复指数
        lam_pow = self.eigenvalues.unsqueeze(0) ** k.unsqueeze(1)   # (T, r)
        scaled = lam_pow * self.amplitudes.unsqueeze(0)             # (T, r)
        out = scaled @ self.modes.t()                              # (T, D) cplx
        return out.real

    def reconstruct(self, n_steps: _typing.Union[int, None] = None) -> torch.Tensor:
        """重构训练区间（或指定步数）的全场轨迹，等价 predict。"""
        return self.predict(n_steps if n_steps is not None else self.eigenvalues.shape[0])

    # ── 诊断量 ───────────────────────────────────────────────────
    def frequencies(self) -> torch.Tensor:
        """各模态频率 f = Im(ω)/2π。"""
        return self.omega.imag / (2 * torch.pi)

    def growth_rates(self) -> torch.Tensor:
        """各模态增长率 Re(ω)（<0 衰减，>0 增长，≈0 等幅振荡）。"""
        return self.omega.real
