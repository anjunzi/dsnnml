# dsnnml/models/reduction/rbf.py
"""RBF 升维器 —— 高低维耦合接口（IF-01/IF-02）的散点插值升维（方案 6.3.1.2）。

动机：降阶代理在**少量界面单元**（法兰口 12~48 单元）上给出值，仿真总线需要把它升维到
**稠密 CFD 网格节点**（N×M 面矩阵）作为发动机进口边界条件。RBF（径向基函数）是标准的
散点数据插值方法：
    f(y) = Σ_i w_i · φ(‖y − x_iₛ‖) ,   φ(r)=√(r²+c²)（Multiquadric 型）

关键洞察（沿用 POD「在线纯 matmul」哲学）：粗单元坐标 {x_iₛ} 与目标网格 {y_k} 在**设计期固定**，
故从「源值 f_source(S)」到「目标值 f_target(G)」的映射是一个**线性算子**，可离线烘焙：
    f_target = Ψ · Φ⁻¹ · f_source = W · f_source
    Φ_ij = φ(‖xᵢ − xⱼ‖)  (S×S),   Ψ_kj = φ(‖y_k − xⱼ‖)  (G×S),   W = Ψ Φ⁻¹  (G×S)
在线升维 = `f_source @ Wᵀ`，一次 matmul，微秒级、天然 ONNX 友好，契合 FMU 实时预算。

两段式：
  离线 fit(source_coords, target_coords[, samples]) — 选形状参数 c（LOOCV）+ 烘焙算子 W（buffer）
  在线 lift(f_source) — 纯 matmul

形状参数 c 经留一交叉验证（LOOCV，Rippa 1999 闭式：eᵢ = wᵢ/(Φ⁻¹)ᵢᵢ）自适应选取；
无样本时回退到「源点平均最近邻距」启发式。小岭项 λ 稳定病态 Φ。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn


@dataclass
class RBFLifterConfig:
    source_dim: int                          # 源界面单元数 S
    target_dim: int                          # 目标网格节点数 G
    coord_dim: int                           # 坐标维（2=环面 r,θ；3=空间）
    field_variables: _typing.List[str] = field(default_factory=list)


class RBFFitReport(NamedTuple):
    """fit 诊断：便于写入模型卡片 / 判断插值是否稳健。"""
    source_dim: int
    target_dim: int
    coord_dim: int
    c: float                                 # 选用的形状参数
    loocv_error: float                       # 该 c 下的 LOOCV 误差（无样本时为 nan）
    condition_number: float                  # Φ 的条件数（病态预警）


def _multiquadric(dist: torch.Tensor, c: float) -> torch.Tensor:
    """Multiquadric RBF：φ(r)=√(r²+c²)。"""
    return torch.sqrt(dist**2 + c**2)


def _regularize(phi: torch.Tensor, ridge: float) -> torch.Tensor:
    """对角加**相对**岭项：ridge·mean(diag(Φ))·I，稳定规则网格上 multiquadric 的病态。

    绝对岭项（如 1e-8）相对 Φ 尺度 O(c) 可忽略、不起作用；规则网格上 Φ 近奇异会让 LOOCV
    与权重数值爆炸。改用相对岭项后既不显著伤插值精度，又把条件数压回可用区间。
    """
    s = phi.shape[0]
    scale = float(phi.diagonal().mean()).__abs__() + 1e-12
    return phi + ridge * scale * torch.eye(s, dtype=phi.dtype)


def _loocv_error(phi: torch.Tensor, samples: torch.Tensor, ridge: float) -> float:
    """Rippa(1999) 闭式 LOOCV：eᵢ = wᵢ/(Φ⁻¹)ᵢᵢ，对多组样本取均方根均值。

    phi: (S,S) RBF 矩阵；samples: (M,S) M 组源点观测值。返回标量 LOOCV 误差。
    """
    inv = torch.linalg.inv(_regularize(phi, ridge))
    # Multiquadric matrices are not positive definite: negative inverse
    # diagonals are valid. Clamping them to a positive epsilon corrupts LOO
    # residuals and can select the wrong shape parameter.
    inv_diag = torch.diagonal(inv)                         # (S,)
    if not torch.isfinite(inv).all() or (inv_diag == 0).any():
        raise ValueError("LOOCV inverse diagonal must be finite and nonzero")
    w = samples @ inv.t()                                  # (M,S) 每组的权重
    err = w / inv_diag                                     # (M,S) 逐点 LOO 误差
    score = err.pow(2).mean().sqrt()
    if not torch.isfinite(score):
        raise ValueError("LOOCV error must be finite")
    return float(score)


class RBFLifter(nn.Module):
    """RBF 散点升维模块（在线路径纯 matmul，ONNX 友好）。

    buffer：
      lift_operator   (G, S)   烘焙的线性升维算子 W = Ψ Φ⁻¹
      source_coords   (S, d)   源界面单元坐标
      target_coords   (G, d)   目标网格节点坐标
    """

    def __init__(self, config: RBFLifterConfig):
        super().__init__()
        self.config = config
        G, S, d = config.target_dim, config.source_dim, config.coord_dim
        self.register_buffer("lift_operator", torch.zeros(G, S))
        self.register_buffer("source_coords", torch.zeros(S, d))
        self.register_buffer("target_coords", torch.zeros(G, d))
        self.c: float = 1.0

    # ── 离线拟合 ─────────────────────────────────────────────────
    @classmethod
    def fit(
        cls,
        source_coords: torch.Tensor,
        target_coords: torch.Tensor,
        *,
        c: _typing.Union[float, None] = None,
        samples: _typing.Union[torch.Tensor, None] = None,
        c_candidates: _typing.Union[torch.Tensor, None] = None,
        ridge: float = 1e-6,
        field_variables: _typing.Union[_typing.List[str], None] = None,
    ) -> _typing.Tuple[RBFLifter, RBFFitReport]:
        """拟合升维算子。

        source_coords: (S, d) 源界面单元坐标；target_coords: (G, d) 目标网格节点坐标。
        c:        显式形状参数；None 时自动选（有 samples 走 LOOCV，否则启发式）。
        samples:  (M, S) 可选，M 组源点观测值，用于 LOOCV 选 c。
        c_candidates: 候选 c 网格（None 时按源点尺度自动生成）。
        ridge:    Φ 对角小岭项，稳定病态。
        """
        source_coords = source_coords.float()
        target_coords = target_coords.float()
        if source_coords.dim() != 2 or target_coords.dim() != 2:
            raise ValueError("coords 必须是 (N, d) 二维")
        if source_coords.shape[1] != target_coords.shape[1]:
            raise ValueError("source/target 坐标维不一致")
        S, d = source_coords.shape
        G = target_coords.shape[0]

        d_ss = torch.cdist(source_coords, source_coords)   # (S,S)
        # 源点平均最近邻距（启发式 c 与候选尺度）
        nn_dist = d_ss + torch.eye(S) * d_ss.max()
        mean_nn = float(nn_dist.min(dim=1).values.mean())

        loocv = float("nan")
        if c is None:
            if samples is not None:
                if c_candidates is None:
                    c_candidates = mean_nn * torch.logspace(-1, 1.0, 12)
                best_c, best_e = float(c_candidates[0]), float("inf")
                for cc in c_candidates:
                    e = _loocv_error(_multiquadric(d_ss, float(cc)),
                                     samples.float(), ridge)
                    if e < best_e:
                        best_e, best_c = e, float(cc)
                c, loocv = best_c, best_e
            else:
                c = mean_nn                                # 无样本启发式

        phi = _regularize(_multiquadric(d_ss, c), ridge)
        psi = _multiquadric(torch.cdist(target_coords, source_coords), c)  # (G,S)
        # W = Ψ Φ⁻¹  ⇔  解 Φ Wᵀ = Ψᵀ（更稳，避免显式求逆）
        w_t = torch.linalg.solve(phi, psi.t())             # (S,G)
        W = w_t.t().contiguous()                           # (G,S)
        cond = float(torch.linalg.cond(phi))

        cfg = RBFLifterConfig(
            source_dim=S, target_dim=G, coord_dim=d,
            field_variables=field_variables or [],
        )
        lifter = cls(cfg)
        with torch.no_grad():
            lifter.lift_operator.copy_(W)
            lifter.source_coords.copy_(source_coords)
            lifter.target_coords.copy_(target_coords)
        lifter.c = float(c)
        report = RBFFitReport(
            source_dim=S, target_dim=G, coord_dim=d,
            c=float(c), loocv_error=loocv, condition_number=cond,
        )
        return lifter, report

    # ── 在线升维（纯 matmul）─────────────────────────────────────
    def lift(self, f_source: torch.Tensor) -> torch.Tensor:
        """源值 → 目标网格值。f_source: (..., S) → (..., G)，纯 matmul。"""
        if f_source.shape[-1] != self.config.source_dim:
            raise ValueError(
                f"f_source 末维 {f_source.shape[-1]} ≠ source_dim {self.config.source_dim}"
            )
        return f_source @ self.lift_operator.t()

    def lift_channels(self, f_source: torch.Tensor) -> torch.Tensor:
        """多通道升维：对空间维 S 应用升维算子，逐通道独立。

        f_source: (..., S, V) → (..., G, V)。用 transpose+matmul（ONNX 原生、快于 einsum）。
        各界面变量(Pt/Tt/W/α)共享同一空间升维算子 W（坐标相同）。
        """
        if f_source.shape[-2] != self.config.source_dim:
            raise ValueError(
                f"f_source 倒二维 {f_source.shape[-2]} ≠ source_dim {self.config.source_dim}"
            )
        # (..., S, V) → (..., V, S) @ Wᵀ(S,G) → (..., V, G) → (..., G, V)
        return (f_source.transpose(-1, -2) @ self.lift_operator.t()).transpose(-1, -2)

    def forward(self, f_source: torch.Tensor) -> torch.Tensor:
        return self.lift(f_source)
