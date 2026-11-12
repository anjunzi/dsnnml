# dsnnml/models/transition_layer.py
"""数据振荡消除（推理侧）—— 平滑过渡层 + 模态截断误差补偿（方案 6.5.1 / 6.5.3）。

  · SmoothTransitionLayer —— 动态高低维切换的平滑过渡（6.5.3）：切换窗口内对高维/低维输出
    按平滑权重混合，消除切换时刻的阶跃/振荡。`y(t)=w(t)·y_high+(1−w(t))·y_low`。
    权重 w(t) 取平滑阶梯函数：cubic（doc 式 `1−3τ²+2τ³`，端点一阶导为 0，C¹）或
    quintic（`1−(6τ⁵−15τ⁴+10τ³)`，端点一、二阶导均为 0，真正 C²）。

  · ModalTruncationCompensator —— 模态截断误差补偿（6.5.1）：用三层前馈网络从低阶模态系数
    估计被截断的高阶系数；没有残差跳连。误差改善取决于数据，不保证固定恢复比例。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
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
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (config.t_start, config.t_end))
                or config.t_end <= config.t_start or not math.isfinite(config.t_end - config.t_start)):
            raise ValueError("t_end 必须 > t_start，窗口端点及长度必须有限")
        if config.smoothness not in ("c1", "c2"):
            raise ValueError("smoothness 仅 c1/c2")
        self.config = config

    def weight(self, t: torch.Tensor) -> torch.Tensor:
        """过渡权重 w(t)∈[0,1]（t≤t₀→1，t≥t₁→0）。t 可为标量/张量。"""
        t = torch.as_tensor(t)
        if t.dtype not in (torch.float32, torch.float64) or not torch.isfinite(t).all():
            raise ValueError("过渡时间必须为有限float32/float64")
        # Evaluate in float64 to retain physical-window precision and avoid
        # cancellation near the low-weight endpoint; retain caller dtype.
        tau = ((t.double() - self.config.t_start) / (self.config.t_end - self.config.t_start)).clamp(0.0, 1.0)
        if self.config.smoothness == "c2":
            weight = (1 - tau)**3 * (1 + 3 * tau + 6 * tau**2)
        else:
            weight = (1 - tau)**2 * (1 + 2 * tau)
        return weight.clamp(0, 1).to(t.dtype)

    def blend(self, t: torch.Tensor, y_high: torch.Tensor, y_low: torch.Tensor) -> torch.Tensor:
        """混合：y=w·y_high+(1−w)·y_low。w 由 t 决定，广播到输出末维。"""
        if (not isinstance(y_high, torch.Tensor) or not isinstance(y_low, torch.Tensor)
                or y_high.shape != y_low.shape or y_high.dtype != y_low.dtype
                or y_high.device != y_low.device or y_high.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(y_high).all() or not torch.isfinite(y_low).all()):
            raise ValueError("两侧输出须为同形状/类型/设备的有限浮点张量，且物理语义由调用方保证")
        w = self.weight(t)
        if w.ndim > y_high.ndim or tuple(w.shape) != tuple(y_high.shape[:w.ndim]):
            raise ValueError("时间须为标量或与输出前导维度逐项一致，不支持隐式交叉广播")
        w = w.to(device=y_high.device, dtype=y_high.dtype)
        while w.dim() < y_high.dim():
            w = w.unsqueeze(-1)
        return w * y_high + (1.0 - w) * y_low


class ModalTruncationCompensator(nn.Module):
    """模态截断补偿网络：低阶系数 → 估计高阶（被截断）系数（6.5.1）。

    输入 a_low (..., n_low)，输出 a_high (..., n_high)。两隐层GELU MLP，
    n_high是补预测的系数数量，不是完整POD阶数。监督数据必须使用同一POD基底、
    均值及模态顺序；本类不验证这些来源，也不执行场重建或生产训练。
    合法尺寸均为正整数；保留net.0/2/4权重布局及纯前馈ONNX导出路径。
    """

    def __init__(self, n_low: int, n_high: int, hidden: int = 64):
        super().__init__()
        for name, value in (("n_low", n_low), ("n_high", n_high), ("hidden", hidden)):
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer")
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
