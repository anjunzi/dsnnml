# dsnnml/models/reduction/_common.py
"""降阶族共享工具：按累计能量阈值确定保留秩。

POD（奇异值能量）与 DMD（截断 SVD 能量）此前各有一份几乎相同的「按能量阈值选秩」逻辑，
归位到 `reduction/` 子包后统一为本函数，消除重复。
"""

from __future__ import annotations

import typing as _typing

import torch


def resolve_rank_by_energy(
    singular_values: torch.Tensor,
    n_modes: _typing.Union[int, None],
    energy_threshold: float,
) -> int:
    """按固定模态数或累计能量阈值确定保留秩 r。

    singular_values: 一维奇异值张量（降序）。给定 n_modes 用固定值；否则取使累计能量占比
    ≥ energy_threshold 的最小秩。
    """
    total = int(singular_values.numel())
    if n_modes is not None:
        if not 1 <= n_modes <= total:
            raise ValueError(f"n_modes={n_modes} 越界（可用 1..{total}）")
        return n_modes
    if not 0.0 < energy_threshold <= 1.0:
        raise ValueError(f"energy_threshold 须 ∈ (0,1]，得到 {energy_threshold}")
    energy = singular_values.pow(2)
    ratio = energy / energy.sum().clamp(min=1e-12)
    cum = torch.cumsum(ratio, dim=0)
    idx = torch.searchsorted(cum, torch.tensor(energy_threshold, dtype=cum.dtype))
    return int(min(idx.item() + 1, total))
