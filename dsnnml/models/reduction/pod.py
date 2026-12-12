# dsnnml/models/reduction/pod.py
"""
POD（Proper Orthogonal Decomposition）降维器 —— 高维空间场的降维基座。

动机：畸变场 / 三维代理空间等是高维场量（数百~数千自由度），直接让在线模型预测
全场既慢又难 ONNX 导出。POD 用一组**正交模态**把全场压成 r 个系数（r≪D）：
    x ≈ field_mean + Σ_k c_k · φ_k          （φ_k 为第 k 个 POD 模态）
在线只需预测/搬运 r 个系数，重建是一次矩阵乘 —— 微秒级、天然 ONNX 友好，
契合 FMU p99<500µs 预算，且不触碰任何已锁定契约（纯加法新增）。

两段式：
  离线 fit(snapshots)  — SVD 求 field_mean + 正交基 basis(D×r) + 能量谱，存为 buffer
  在线 encode/decode   — 纯 matmul：encode=(x-mean)·basis；decode=c·basisᵀ+mean

模态数 r 的确定：给定 n_modes 用固定值；否则按累计能量 ≥ energy_threshold 自动选。
basis 的列两两正交且单位化（取自 SVD 右奇异向量），故 encode/decode 是正交投影。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn

from ._common import resolve_rank_by_energy


@dataclass
class PODReducerConfig:
    # ── 接口规格 ──────────────────────────────────────────────
    field_dim: int                         # 全场自由度 D（如 40 探针 × 通道）
    n_modes: int                           # 保留模态数 r（由 fit 解析或显式指定）
    field_variables: _typing.List[str] = field(default_factory=list)  # 可选：场变量名元数据


class PODFitReport(NamedTuple):
    """fit 诊断信息：便于记录到模型卡片 / 判断压缩是否合理。"""
    field_dim: int
    n_modes: int
    n_snapshots: int
    energy_captured: float                 # 保留模态累计能量占比 ∈ (0,1]
    compress_ratio: float                  # r / D
    singular_values: _typing.List[float]


class PODReducer(nn.Module):
    """
    POD 降维 / 重建模块（在线路径纯 matmul，ONNX 友好）。

    buffer：
      field_mean        (D,)    场均值
      basis             (D, r)  正交模态（列正交单位化）
      explained_var     (r,)    各保留模态的能量占比
    """

    def __init__(self, config: PODReducerConfig):
        super().__init__()
        self.config = config
        D, r = config.field_dim, config.n_modes
        self.register_buffer("field_mean", torch.zeros(D))
        self.register_buffer("basis", torch.zeros(D, r))
        self.register_buffer("explained_var", torch.zeros(r))

    # ── 离线拟合 ─────────────────────────────────────────────────
    @classmethod
    def fit(
        cls,
        snapshots: torch.Tensor,
        *,
        n_modes: _typing.Union[int, None] = None,
        energy_threshold: float = 0.99,
        field_variables: _typing.Union[_typing.List[str], None] = None,
    ) -> _typing.Tuple[PODReducer, PODFitReport]:
        """
        对快照矩阵做 POD。

        snapshots: (N, D)，N 个全场样本（如 N 个时刻的畸变场）。
        返回 (已填充 buffer 的 PODReducer, PODFitReport)。
        """
        if snapshots.ndim != 2:
            raise ValueError(f"snapshots 须为 (N, D) 二维，得到 {tuple(snapshots.shape)}")
        x = snapshots.to(torch.float32)
        n, d = x.shape
        if n < 2:
            raise ValueError("POD 至少需要 2 个快照")

        mean = x.mean(dim=0)
        centered = x - mean
        # 经济型 SVD：centered = U diag(S) Vh，Vh 行为右奇异向量（场空间正交基）
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        energy_ratio = s.pow(2) / s.pow(2).sum().clamp(min=1e-12)

        r = resolve_rank_by_energy(s, n_modes, energy_threshold)
        basis = vh[:r].t().contiguous()              # (D, r)，列正交单位化
        kept_ratio = energy_ratio[:r]

        cfg = PODReducerConfig(
            field_dim=d, n_modes=r,
            field_variables=list(field_variables or []),
        )
        model = cls(cfg)
        with torch.no_grad():
            model.field_mean.copy_(mean)
            model.basis.copy_(basis)
            model.explained_var.copy_(kept_ratio)

        report = PODFitReport(
            field_dim=d, n_modes=r, n_snapshots=n,
            energy_captured=float(kept_ratio.sum()),
            compress_ratio=r / d,
            singular_values=s[:r].tolist(),
        )
        return model, report

    # ── 在线路径（ONNX 友好）─────────────────────────────────────
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """全场 → POD 系数。x: (..., D) → (..., r)。"""
        return (x - self.field_mean) @ self.basis

    def decode(self, coeff: torch.Tensor) -> torch.Tensor:
        """POD 系数 → 重建全场。coeff: (..., r) → (..., D)。"""
        return coeff @ self.basis.t() + self.field_mean

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """投影重建：x → x̂（先 encode 再 decode），即到模态子空间的正交投影。"""
        return self.decode(self.encode(x))

    # ── 诊断 ─────────────────────────────────────────────────────
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """相对 L2 重建误差：‖x − x̂‖ / ‖x − mean‖（沿场维，按样本平均）。"""
        x_hat = self.forward(x)
        num = torch.linalg.norm(x - x_hat, dim=-1)
        den = torch.linalg.norm(x - self.field_mean, dim=-1).clamp(min=1e-12)
        return (num / den).mean()

    @property
    def energy_captured(self) -> float:
        return float(self.explained_var.sum())
