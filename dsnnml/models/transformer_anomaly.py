# dsnnml/models/transformer_anomaly.py
"""Transformer 异常检测 —— 试验数据有效性 / 多传感器异常检测（方案 5.3.2.4）。

用途：试验数据质量监控——识别传感器异常跳变、数据丢失、超量程等（表5-4）。基于自注意力
的编码器对多传感器序列做**重构**，重构误差大的样本/时刻判为异常（无监督，训练于正常数据）。

与 0 维黑匣 LSTM 不同，本架构是**离线分析工具**（非 1ms FMU 实时环），故用**双向**自注意力
（可看全序列上下文），不受 FMU 因果约束。结构（方案默认，可配）：d_model=256、8 头、4 层、
FFN=1024、GELU、双通道位置编码（正弦固定 + 可学习）。验收（Custom-Aero-Anomaly）：F1≥0.90、AUC≥0.95。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import torch
import torch.nn as nn


@dataclass
class TransformerAnomalyConfig:
    n_sensors: int                          # 传感器通道数（输入特征维）
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ffn_dim: int = 1024
    max_len: int = 2048
    dropout: float = 0.1


class DualPositionalEncoding(nn.Module):
    """双通道位置编码：正弦/余弦固定基（buffer）+ 可学习嵌入（参数），二者相加。"""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("sinusoidal", pe)                 # (max_len, d_model)
        self.learnable = nn.Parameter(torch.zeros(max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        return x + self.sinusoidal[:T].unsqueeze(0) + self.learnable[:T].unsqueeze(0)


class TransformerAnomalyDetector(nn.Module):
    """多传感器序列重构式异常检测器（双向编码器，离线）。

    forward → 重构序列；anomaly_score → 逐样本重构 MSE；detect → 按阈值出异常掩码。
    """

    def __init__(self, config: TransformerAnomalyConfig):
        super().__init__()
        for name in (
            "n_sensors", "d_model", "n_heads", "n_layers", "ffn_dim", "max_len",
        ):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if config.d_model % config.n_heads != 0:
            raise ValueError(f"d_model {config.d_model} 须整除 n_heads {config.n_heads}")
        if not math.isfinite(config.dropout):
            raise ValueError("dropout must be finite")
        self.config = config
        self.input_proj = nn.Linear(config.n_sensors, config.d_model)
        self.pos_enc = DualPositionalEncoding(config.d_model, config.max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.n_heads,
            dim_feedforward=config.ffn_dim, dropout=config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)
        self.output_proj = nn.Linear(config.d_model, config.n_sensors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, n_sensors) → 重构 (B, T, n_sensors)。"""
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        return self.output_proj(h)

    def anomaly_score(self, x: torch.Tensor, *, per_step: bool = False) -> torch.Tensor:
        """重构误差异常分。per_step=False → (B,) 逐样本；True → (B,T) 逐时刻。"""
        recon = self.forward(x)
        se = (recon - x).pow(2)
        return se.mean(dim=-1) if per_step else se.mean(dim=(1, 2))

    def detect(self, x: torch.Tensor, threshold: float, *, per_step: bool = False) -> torch.Tensor:
        """异常分 > threshold 即判异常，返回布尔掩码。"""
        return self.anomaly_score(x, per_step=per_step) > threshold
