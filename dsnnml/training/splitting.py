# dsnnml/training/splitting.py
"""分层抽样划分 —— 稳态工况点数据的分布保持切分（功能拆分表 1.2）。

时序数据必须 temporal 切分（已有，防泄露）；**稳态工况点/事件样本**（互相独立）则应
**分层抽样**：按层键（工况类别/事件类型/科目标签，或连续变量分箱）在每层内独立按比例
切分，保证 train/val/test 的分布一致——避免随机切分时小层被整层分到一侧。

`stratified_split(labels, ratios)` 返回三段索引；连续变量先 `bin_labels` 分箱再分层。
"""

from __future__ import annotations

import typing as _typing
from typing import NamedTuple

import torch


class SplitIndices(NamedTuple):
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def bin_labels(values: torch.Tensor, n_bins: int = 5) -> torch.Tensor:
    """连续变量 → 等宽分箱标签 (N,) long，供分层键使用。"""
    v = values.flatten().float()
    lo, hi = v.min(), v.max()
    if (hi - lo) < 1e-12:
        return torch.zeros_like(v, dtype=torch.long)
    idx = ((v - lo) / (hi - lo) * n_bins).long().clamp(max=n_bins - 1)
    return idx


def stratified_split(
    labels: torch.Tensor,
    ratios: _typing.Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> SplitIndices:
    """按层标签分层抽样切分为 train/val/test 索引。

    labels: (N,) 整型层标签（工况/事件/科目/分箱）。每层内部打乱后按 ratios 切分，
    保证各层在三段中的占比一致。ratios 和须为 1。
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios 之和须为 1，得到 {sum(ratios)}")
    labels = labels.flatten().long()
    gen = torch.Generator().manual_seed(seed)
    tr_parts, va_parts, te_parts = [], [], []
    for lab in labels.unique():
        idx = (labels == lab).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=gen)]
        n = idx.numel()
        n_tr = int(round(n * ratios[0]))
        n_va = int(round(n * ratios[1]))
        n_tr = min(n_tr, n)
        n_va = min(n_va, n - n_tr)
        tr_parts.append(idx[:n_tr])
        va_parts.append(idx[n_tr:n_tr + n_va])
        te_parts.append(idx[n_tr + n_va:])

    def cat(ps):
        return torch.cat(ps) if ps else torch.empty(0, dtype=torch.long)

    return SplitIndices(train=cat(tr_parts), val=cat(va_parts), test=cat(te_parts))
