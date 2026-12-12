# dsnnml/export/step_wrapper.py
"""
ONNX-exportable 单步推理包装器。

Phase 1 仅包含 LSTM 层 + 归一化 + 输出投影，所有张量形状静态。
Phase 2 加入固定形状掩码注意力（KV 缓存预分配 seq_len 大小）。

ONNX 模型签名（以 hidden_dims=[128,128,64] 为例）：
  输入：x_t(1,input_dim), h_0(1,1,128), c_0(1,1,128),
        h_1(1,1,128), c_1(1,1,128), h_2(1,1,64), c_2(1,1,64)
  输出：y_t(1,output_dim), h_0_new(1,1,128), c_0_new(1,1,128), ...
"""

from __future__ import annotations

import typing as _typing

import torch
import torch.nn as nn

from dsnnml.models.lstm_blackbox import LSTMBlackbox


class ONNXStepWrapper(nn.Module):
    """
    将 LSTMBlackbox.step() 的推理路径展开为静态图，
    所有 buffer（归一化统计量）直接从 base_model 克隆，
    保证和训练时相同的归一化逻辑进入 ONNX 图。
    """

    def __init__(self, base_model: LSTMBlackbox):
        super().__init__()

        # 克隆 buffer（不共享权重，独立保存进 ONNX）
        self.register_buffer("input_mean", base_model.input_mean.clone())   # type: ignore[attr-defined]
        self.register_buffer("input_std", base_model.input_std.clone())     # type: ignore[attr-defined]
        self.register_buffer("output_mean", base_model.output_mean.clone()) # type: ignore[attr-defined]
        self.register_buffer("output_std", base_model.output_std.clone())   # type: ignore[attr-defined]

        # 共享 LSTM 权重（不复制参数）
        self.lstm_layers = base_model.lstm_layers
        self.output_proj = base_model.output_proj

        # 结构信息（用于生成 ONNX 输入输出名称）
        self.hidden_dims: _typing.List[int] = base_model.config.hidden_dims
        self.num_layers: int = len(self.hidden_dims)
        self.input_dim: int = base_model.config.input_dim
        self.output_dim: int = base_model.config.output_dim

    def forward(
        self,
        x_t: torch.Tensor,
        *hc_states: torch.Tensor,
    ) -> _typing.Tuple[torch.Tensor, ...]:
        """
        x_t:       (1, input_dim)
        hc_states: h_0, c_0, h_1, c_1, ..., h_N, c_N
                   每个 shape (1, 1, hidden_dim_i)

        返回: (y_t, h_0_new, c_0_new, ..., h_N_new, c_N_new)
        """
        # 归一化
        x = (x_t - self.input_mean) / self.input_std   # type: ignore[attr-defined]
        h = x.unsqueeze(1)  # (1, 1, input_dim)

        new_states: _typing.List[torch.Tensor] = []
        for i, lstm in enumerate(self.lstm_layers):
            h_i = hc_states[2 * i]
            c_i = hc_states[2 * i + 1]
            h, (new_h, new_c) = lstm(h, (h_i, c_i))
            new_states.extend([new_h, new_c])

        # 取单步输出，去掉 seq 维度
        y = self.output_proj(h[:, 0, :])               # (1, output_dim)
        y = y * self.output_std + self.output_mean      # type: ignore[attr-defined]

        return (y, *new_states)

    # ── 辅助方法：供 ONNXExporter 使用 ──────────────────────────

    def input_names(self) -> _typing.List[str]:
        names = ["x_t"]
        for i in range(self.num_layers):
            names += [f"h_{i}", f"c_{i}"]
        return names

    def output_names(self) -> _typing.List[str]:
        names = ["y_t"]
        for i in range(self.num_layers):
            names += [f"h_{i}_new", f"c_{i}_new"]
        return names

    def dummy_inputs(
        self, device: torch.device = torch.device("cpu")
    ) -> _typing.Tuple[torch.Tensor, ...]:
        """生成 ONNX export 用的虚拟输入（正确形状，随机值）"""
        x_t = torch.randn(1, self.input_dim, device=device)
        hc: _typing.List[torch.Tensor] = []
        for dim in self.hidden_dims:
            hc.append(torch.zeros(1, 1, dim, device=device))
            hc.append(torch.zeros(1, 1, dim, device=device))
        return (x_t, *hc)
