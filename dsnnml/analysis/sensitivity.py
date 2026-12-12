# dsnnml/analysis/sensitivity.py
"""全局敏感性分析 —— 识别影响仿真精度的关键输入（方案 6.6.1）。

为精度控制提供决策依据：哪些输入/参数对输出方差贡献最大（→ 优先标定/滤波/鲁棒优化）。
两类标准方法：

  · sobol_indices（方差分解，Saltelli 估计）：一阶指数 Sᵢ=单独 xᵢ 对输出方差的占比；
    全阶指数 S_Tᵢ=含 xᵢ 全部交互的占比。S_Tᵢ−Sᵢ 即交互强度。评估精确，成本 N·(d+2) 次。
  · morris_screening（基本效应筛选）：μ*=平均绝对基本效应（影响大小排序）、σ=效应离散度
    （非线性/交互信号）。成本低，适合先粗筛再 Sobol 细算。

被分析对象为黑盒 `f: (N,d) → (N,)`（标量输出；多输出可逐分量调用）。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class SobolResult:
    first_order: _typing.List[float]                 # Sᵢ
    total_order: _typing.List[float]                 # S_Tᵢ
    input_names: _typing.List[str]

    def ranking(self) -> _typing.List[int]:
        """按全阶指数降序的输入下标。"""
        return sorted(range(len(self.total_order)), key=lambda i: -self.total_order[i])

    def format(self) -> str:
        lines = ["[Sobol 敏感性] 输入  一阶Sᵢ  全阶S_Tᵢ  交互"]
        for i in self.ranking():
            name = self.input_names[i] if i < len(self.input_names) else f"x{i}"
            inter = self.total_order[i] - self.first_order[i]
            lines.append(f"  {name:10s} {self.first_order[i]:6.3f} {self.total_order[i]:6.3f} {inter:6.3f}")
        return "\n".join(lines)


@dataclass
class MorrisResult:
    mu_star: _typing.List[float]                     # 平均绝对基本效应
    sigma: _typing.List[float]                       # 基本效应标准差
    input_names: _typing.List[str]

    def ranking(self) -> _typing.List[int]:
        return sorted(range(len(self.mu_star)), key=lambda i: -self.mu_star[i])


def _to_bounds(bounds) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    b = torch.as_tensor(bounds, dtype=torch.float64)
    if b.dim() != 2 or b.shape[1] != 2:
        raise ValueError("bounds 须为 (d, 2) 的 [lo, hi]")
    return b[:, 0], b[:, 1]


def _scale(unit: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return lo + unit * (hi - lo)


def sobol_indices(
    f: Callable[[torch.Tensor], torch.Tensor],
    bounds,
    *,
    n_samples: int = 1024,
    seed: int = 0,
    input_names: _typing.Union[_typing.List[str], None] = None,
) -> SobolResult:
    """方差型全局敏感性（Saltelli 采样 + Sobol/Jansen 估计）。

    f: (N,d)→(N,)；bounds: (d,2) 各输入 [lo,hi]；n_samples=基样本数 N（总评估 N·(d+2)）。
    """
    lo, hi = _to_bounds(bounds)
    d = lo.numel()
    g = torch.Generator().manual_seed(seed)
    A = _scale(torch.rand(n_samples, d, generator=g, dtype=torch.float64), lo, hi)
    B = _scale(torch.rand(n_samples, d, generator=g, dtype=torch.float64), lo, hi)

    with torch.no_grad():
        fA = f(A).flatten().double()
        fB = f(B).flatten().double()
    var = torch.var(torch.cat([fA, fB]), unbiased=False).clamp_min(1e-30)

    first, total = [], []
    for i in range(d):
        AB = A.clone()
        AB[:, i] = B[:, i]
        with torch.no_grad():
            fAB = f(AB).flatten().double()
        # 一阶（Saltelli 2010）：Sᵢ = mean(fB·(fAB − fA)) / Var
        s_i = (fB * (fAB - fA)).mean() / var
        # 全阶（Jansen 1999）：S_Tᵢ = mean((fA − fAB)²) / (2 Var)
        st_i = ((fA - fAB) ** 2).mean() / (2 * var)
        first.append(float(s_i.clamp(min=0.0, max=1.0)))
        total.append(float(st_i.clamp(min=0.0)))

    names = input_names or [f"x{i}" for i in range(d)]
    return SobolResult(first_order=first, total_order=total, input_names=names)


def morris_screening(
    f: Callable[[torch.Tensor], torch.Tensor],
    bounds,
    *,
    n_trajectories: int = 64,
    delta_frac: float = 0.1,
    seed: int = 0,
    input_names: _typing.Union[_typing.List[str], None] = None,
) -> MorrisResult:
    """Morris 基本效应筛选：随机基点 + 逐因子扰动，统计 μ*（平均绝对效应）/σ。

    delta_frac：扰动步长占各维量程的比例。成本 n_trajectories·(d+1) 次。
    """
    lo, hi = _to_bounds(bounds)
    d = lo.numel()
    span = (hi - lo)
    delta = delta_frac
    g = torch.Generator().manual_seed(seed)

    ee = torch.zeros(n_trajectories, d, dtype=torch.float64)
    for t in range(n_trajectories):
        base_unit = torch.rand(d, generator=g, dtype=torch.float64) * (1 - delta)  # 留出扰动空间
        base = _scale(base_unit, lo, hi).unsqueeze(0)
        with torch.no_grad():
            f_base = f(base).flatten().double()
        for i in range(d):
            pert_unit = base_unit.clone()
            pert_unit[i] = pert_unit[i] + delta
            pert = _scale(pert_unit, lo, hi).unsqueeze(0)
            with torch.no_grad():
                f_pert = f(pert).flatten().double()
            ee[t, i] = (f_pert - f_base) / (delta * span[i])

    mu_star = ee.abs().mean(dim=0)
    sigma = ee.std(dim=0)
    names = input_names or [f"x{i}" for i in range(d)]
    return MorrisResult(mu_star=mu_star.tolist(), sigma=sigma.tolist(), input_names=names)
