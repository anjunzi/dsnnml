# dsnnml/models/cnn_field.py
"""CNN 规则网格场编码器 —— 规则网格数据的局部特征提取（方案 5.3.2.2）。

处理规则网格场（S1/S2 流面、周向截面温度/压力场）：多层 3×3 卷积堆叠做局部特征提取与
层次化表征，输出网格特征向量，或挂回归头输出监督目标向量。
生产 API 使用独立 grid_regression 形状（规则网格→目标向量），不输出逐网格点稠密场。
encode() 保留为算法库接口；特征与 GNN 的生产组合尚未接线，精度由真实数据验收决定。

结构（方案默认，可配）：通道 in→64→128→256，3×3 卷积堆叠 + BN + ReLU，自适应池化为
256-d 网格特征向量。卷积为 ONNX 原生算子。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class CNNFieldConfig:
    in_channels: int                         # 输入通道数（如多物理量场）
    channels: _typing.List[int] = field(default_factory=lambda: [64, 128, 256])
    n_outputs: int = 1                       # 回归头输出维（0=仅出特征向量）
    kernel_size: int = 3


class CNNFieldEncoder(nn.Module):
    """规则网格场卷积编码器（+可选回归头）。

    encode(x) → (B, C_last) 网格特征向量；forward(x) → (B, n_outputs) 回归。
    """

    def __init__(self, config: CNNFieldConfig):
        super().__init__()
        self.config = config
        k, pad = config.kernel_size, config.kernel_size // 2
        blocks: _typing.List[nn.Module] = []
        c_in = config.in_channels
        for c_out in config.channels:
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=k, padding=pad),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = config.channels[-1]
        self.head = nn.Linear(self.feature_dim, config.n_outputs) if config.n_outputs > 0 else None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C_in, H, W) → (B, C_last) 网格特征向量。"""
        h = self.conv(x)
        return self.pool(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C_in, H, W) → (B, n_outputs) 回归（n_outputs=0 时返回特征向量）。"""
        feat = self.encode(x)
        return self.head(feat) if self.head is not None else feat
