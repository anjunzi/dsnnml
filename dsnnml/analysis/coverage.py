# dsnnml/analysis/coverage.py
"""样本覆盖性分析 —— 评估样本对工况空间/边界的覆盖程度（功能拆分表 6.3）。

训练数据若没铺满工况包线，模型在空窗区就是外推（风险高）。本组件量化覆盖：

  · 网格占据率 grid_coverage —— 把工况空间按每维 n_bins 等分成网格，统计**被样本占据的
    格子比例**（维度高时用逐维边缘 + 两两配对投影，避免维度灾难）；
  · 边界覆盖 boundary_coverage —— 各维靠近包线上下边界（边缘 band）内是否有样本
    （外推风险直接相关：边界没样本 = 包线边缘全靠外推）；
  · 空窗报告 —— 每维列出无样本的分箱区间，指哪儿补哪儿。

输入：样本矩阵 X (N,d) + 各维包线 bounds (d,2)。输出结构化 CoverageReport（可入模型卡片）。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field

import torch


@dataclass
class DimCoverage:
    name: str
    marginal_coverage: float                 # 该维边缘分箱占据率 ∈[0,1]
    lower_boundary_covered: bool             # 下边界 band 内有样本
    upper_boundary_covered: bool
    empty_bins: _typing.List[_typing.Tuple[float, float]]    # 无样本的分箱区间 [lo, hi)


@dataclass
class CoverageReport:
    n_samples: int
    n_dims: int
    marginal_coverage: float                 # 各维边缘占据率均值
    pairwise_coverage: float                 # 两两投影网格占据率均值（d≥2）
    boundary_coverage: float                 # 边界 band 覆盖比例（2d 个边界中有样本的占比）
    dims: _typing.List[DimCoverage] = field(default_factory=list)

    def format(self) -> str:
        lines = [f"[样本覆盖性] N={self.n_samples}  边缘占据={self.marginal_coverage:.1%}  "
                 f"两两投影={self.pairwise_coverage:.1%}  边界覆盖={self.boundary_coverage:.1%}"]
        for d in self.dims:
            gaps = "；".join(f"[{a:.3g},{b:.3g})" for a, b in d.empty_bins[:3])
            more = f" 等{len(d.empty_bins)}处" if len(d.empty_bins) > 3 else ""
            lines.append(f"  {d.name:12s} 边缘={d.marginal_coverage:.1%}  "
                         f"下边界{'✓' if d.lower_boundary_covered else '✗'} "
                         f"上边界{'✓' if d.upper_boundary_covered else '✗'}"
                         + (f"  空窗:{gaps}{more}" if d.empty_bins else ""))
        return "\n".join(lines)


def analyze_coverage(
    X: torch.Tensor,
    bounds,
    *,
    n_bins: int = 10,
    boundary_band: float = 0.05,
    dim_names: _typing.Union[_typing.List[str], None] = None,
) -> CoverageReport:
    """样本覆盖性分析。

    X: (N, d) 样本工况矩阵；bounds: (d, 2) 各维包线 [lo, hi]；
    n_bins: 每维分箱数；boundary_band: 边界 band 占量程比例（默认 5%）。
    """
    X = X.detach().float()
    if X.dim() != 2:
        raise ValueError("X 须为 (N, d) 二维")
    b = torch.as_tensor(bounds, dtype=torch.float32)
    if b.dim() != 2 or b.shape[1] != 2 or b.shape[0] != X.shape[1]:
        raise ValueError("bounds 须为 (d, 2) 且与 X 维数一致")
    n, d = X.shape
    lo, hi = b[:, 0], b[:, 1]
    span = (hi - lo).clamp_min(1e-12)

    # 归一化到 [0,1] 后分箱（越界样本 clamp 进边箱）
    U = ((X - lo) / span).clamp(0.0, 1.0)
    bin_idx = (U * n_bins).long().clamp(max=n_bins - 1)      # (N, d)

    names = dim_names or [f"x{i}" for i in range(d)]
    dims: _typing.List[DimCoverage] = []
    marg = []
    for i in range(d):
        occupied = torch.zeros(n_bins, dtype=torch.bool)
        occupied[bin_idx[:, i].unique()] = True
        cov = float(occupied.float().mean())
        marg.append(cov)
        empty = []
        for k in range(n_bins):
            if not occupied[k]:
                a = float(lo[i] + span[i] * k / n_bins)
                bb = float(lo[i] + span[i] * (k + 1) / n_bins)
                empty.append((a, bb))
        low_ok = bool((U[:, i] <= boundary_band).any())
        up_ok = bool((U[:, i] >= 1 - boundary_band).any())
        dims.append(DimCoverage(name=names[i], marginal_coverage=cov,
                                lower_boundary_covered=low_ok,
                                upper_boundary_covered=up_ok, empty_bins=empty))

    # 两两投影网格占据率（d≥2；d=1 记为边缘值）
    if d >= 2:
        pair_covs = []
        for i in range(d):
            for j in range(i + 1, d):
                cells = bin_idx[:, i] * n_bins + bin_idx[:, j]
                pair_covs.append(cells.unique().numel() / (n_bins * n_bins))
        pairwise = float(sum(pair_covs) / len(pair_covs))
    else:
        pairwise = marg[0]

    n_bounds_covered = sum(int(dc.lower_boundary_covered) + int(dc.upper_boundary_covered)
                           for dc in dims)
    return CoverageReport(
        n_samples=n, n_dims=d,
        marginal_coverage=float(sum(marg) / d),
        pairwise_coverage=pairwise,
        boundary_coverage=n_bounds_covered / (2 * d),
        dims=dims,
    )
