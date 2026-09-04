# dsnnml/models/transition_layer.py
"""数据振荡消除（推理侧）—— 平滑过渡层 + 模态截断误差补偿（方案 6.5.1 / 6.5.3）。

  · SmoothTransitionLayer —— 动态高低维切换的平滑过渡（6.5.3）：切换窗口内对高维/低维输出
    按平滑权重混合，消除切换时刻的阶跃/振荡。`y(t)=w(t)·y_high+(1−w(t))·y_low`。
    权重 w(t) 取平滑阶梯函数：cubic（doc 式 `1−3τ²+2τ³`，端点一阶导为 0，C¹）或
    quintic（`1−(6τ⁵−15τ⁴+10τ³)`，端点一、二阶导均为 0，真正 C²）。

  · ModalTruncationCompensator —— 模态截断误差补偿（6.5.1）：用残差网络从低阶模态系数估计
    被截断的高阶系数 `ε=f_ResNet(a_low)≈a_high`，恢复部分截断误差（目标 ~50%）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class SmoothTransitionConfig:
    t_start: float                          # 过渡窗口起点 t₀
    t_end: float                            # 过渡窗口终点 t₁
    smoothness: str = "c1"                  # "c1"(cubic) | "c2"(quintic)


class SmoothTransitionLayer(nn.Module):
    """C¹/C² 平滑过渡：切换窗口内混合高/低维输出，抑制切换振荡。

    t≤t₀ → w=1（全高维）；t≥t₁ → w=0（全低维）；窗口内平滑过渡。
    """

    def __init__(self, config: SmoothTransitionConfig):
        super().__init__()
        if config.t_end <= config.t_start:
            raise ValueError("t_end 必须 > t_start")
        if config.smoothness not in ("c1", "c2"):
            raise ValueError("smoothness 仅 c1/c2")
        self.config = config

    def weight(self, t: torch.Tensor) -> torch.Tensor:
        """过渡权重 w(t)∈[0,1]（t≤t₀→1，t≥t₁→0）。t 可为标量/张量。"""
        t = torch.as_tensor(t, dtype=torch.float32)
        tau = ((t - self.config.t_start) / (self.config.t_end - self.config.t_start)).clamp(0.0, 1.0)
        if self.config.smoothness == "c2":
            step = 6 * tau**5 - 15 * tau**4 + 10 * tau**3   # smootherstep（C²）
        else:
            step = 3 * tau**2 - 2 * tau**3                  # smoothstep（C¹，doc 式）
        return 1.0 - step

    def blend(self, t: torch.Tensor, y_high: torch.Tensor, y_low: torch.Tensor) -> torch.Tensor:
        """混合：y=w·y_high+(1−w)·y_low。w 由 t 决定，广播到输出末维。"""
        w = self.weight(t)
        while w.dim() < y_high.dim():
            w = w.unsqueeze(-1)
        return w * y_high + (1.0 - w) * y_low


class ModalTruncationCompensator(nn.Module):
    """模态截断误差补偿残差网络：低阶系数 → 估计高阶（被截断）系数（6.5.1）。

    输入 a_low (r_low)，输出 â_high (r_high)。两层 MLP + 残差风格（瓶颈隐层），
    监督目标为被 POD 截断的高阶模态真值。在线推理纯前馈、ONNX 友好。
    """

    def __init__(self, n_low: int, n_high: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_low, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_high),
        )
        self.n_low = n_low
        self.n_high = n_high

    def forward(self, a_low: torch.Tensor) -> torch.Tensor:
        return self.net(a_low)
