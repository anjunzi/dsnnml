# dsnnml/models/lstm_blackbox.py
"""
发动机零维黑匣时序代理模型（LSTM + 因果自注意力）

设计决策：
- 单向 LSTM：FMU 逐步推理，双向无法获取未来时刻
- 归一化统计量内置为 buffer：ONNX 导出后无需外部归一化
- 推理状态显式传递：符合 FMI 3.0 Co-Simulation stateful 模式
- Phase 1 仅含 LSTM + 输出投影（注意力在 Phase 2 加入）

两种运行模式（同一套权重）：
  forward(x)          — 训练模式，批量序列，用于梯度更新
  step(x_t, state)    — 推理模式，单步有状态，用于 FMU
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn


@dataclass
class LSTMBlackboxConfig:
    # ── 接口规格 ──────────────────────────────────────────────
    input_dim: int                        # e.g. 7: N1,N2,Wf,P3,T3,P_inlet,T_inlet
    output_dim: int                       # e.g. 3: F,SFC,T4
    input_variables: _typing.List[str] = field(default_factory=list)
    output_variables: _typing.List[str] = field(default_factory=list)

    # ── 架构参数 ──────────────────────────────────────────────
    # 漏斗 encoder（首层宽以编码多时间尺度时序，末层窄不浪费）；方案表6-18 的 64→128→256（倒漏斗）
    # 判为错误。128→128→64 作小数据保守回退，最终首层宽度由 HPO 在真实数据上定。
    hidden_dims: _typing.List[int] = field(default_factory=lambda: [256, 128, 64])
    attention_heads: int = 4              # Phase 2 使用，Phase 1 暂不生效
    seq_len: int = 200                    # 训练窗口长度 / 推理 KV 缓存上限
    dropout: float = 0.1

    # ── 归一化统计量 ──────────────────────────────────────────
    # 训练前调用 compute_normalization_stats() 计算，写回 config 后重新实例化
    # None 表示不归一化（相当于均值 0、标准差 1）
    input_mean: _typing.Union[_typing.List[float], None] = None
    input_std: _typing.Union[_typing.List[float], None] = None
    output_mean: _typing.Union[_typing.List[float], None] = None
    output_std: _typing.Union[_typing.List[float], None] = None


class InferenceState(NamedTuple):
    """
    FMU 推理状态：每次 do_step() 传入和返回。
    打包为 NamedTuple 方便序列化和零状态重置。

    h / c：各层 LSTM 的 hidden / cell state，list 长度 = len(hidden_dims)
    kv_cache：历史隐状态缓存，shape (1, cache_len, last_hidden_dim)
              Phase 1 未使用，保留字段供 Phase 2 扩展
    """
    h: _typing.List[torch.Tensor]
    c: _typing.List[torch.Tensor]
    kv_cache: torch.Tensor


class CausalSelfAttention(nn.Module):
    """
    因果自注意力：t 时刻只能看到 t 及之前的历史。

    训练模式：输入完整序列，用掩码实现因果性（并行计算）
    推理模式：输入 KV 缓存（历史） + 当前步（天然因果）

    Phase 1 不挂载到 LSTMBlackbox，在 Phase 2 中启用。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, (
            f"d_model({d_model}) 必须能被 num_heads({num_heads}) 整除"
        )
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        返回: (batch, seq_len, d_model)，含残差连接
        """
        B, T, C = x.shape
        residual = x

        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def reshape(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape(q), reshape(k), reshape(v)

        # 因果掩码：上三角为 True（被遮蔽），取反后 False=遮蔽
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        # PyTorch 2.0+ scaled_dot_product_attention
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=~causal_mask,
            dropout_p=self.dropout.p if self.training else 0.0,
            scale=self.scale,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        out = self.dropout(out)
        return self.norm(out + residual)


class LSTMBlackbox(nn.Module):
    """
    发动机零维黑匣时序代理模型。

    Phase 1 结构：
      归一化 → 多层单向 LSTM（含层间 dropout） → 输出投影 → 反归一化

    Phase 2 扩展（在此基础上添加）：
      最后一层 LSTM 输出 → CausalSelfAttention → 输出投影
    """

    def __init__(self, config: LSTMBlackboxConfig):
        super().__init__()
        self.config = config

        # ── 归一化统计量（buffer，随模型保存，不参与梯度）──────
        def _register_stats(
            name_mean: str, name_std: str,
            mean_vals: _typing.Union[_typing.List[float], None],
            std_vals: _typing.Union[_typing.List[float], None],
            dim: int,
        ) -> None:
            if mean_vals is not None:
                self.register_buffer(
                    name_mean, torch.tensor(mean_vals, dtype=torch.float32)
                )
                self.register_buffer(
                    name_std,
                    torch.tensor(std_vals, dtype=torch.float32).clamp(min=1e-8),
                )
            else:
                self.register_buffer(name_mean, torch.zeros(dim))
                self.register_buffer(name_std, torch.ones(dim))

        _register_stats(
            "input_mean", "input_std",
            config.input_mean, config.input_std, config.input_dim,
        )
        _register_stats(
            "output_mean", "output_std",
            config.output_mean, config.output_std, config.output_dim,
        )

        # ── LSTM 堆叠（单向）────────────────────────────────────
        self.lstm_layers = nn.ModuleList()
        in_dim = config.input_dim
        for hidden_dim in config.hidden_dims:
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=in_dim,
                    hidden_size=hidden_dim,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=False,  # 单向：推理友好
                )
            )
            in_dim = hidden_dim
        self.inter_dropout = nn.Dropout(config.dropout)

        # ── 输出投影 ─────────────────────────────────────────────
        self.output_proj = nn.Linear(config.hidden_dims[-1], config.output_dim)

        # ── Phase 2 占位（默认不激活）───────────────────────────
        self.attention: _typing.Union[CausalSelfAttention, None] = None

    def enable_attention(self) -> None:
        """Phase 2 调用：启用因果自注意力模块"""
        self.attention = CausalSelfAttention(
            d_model=self.config.hidden_dims[-1],
            num_heads=self.config.attention_heads,
            dropout=self.config.dropout,
        )

    # ── 归一化工具 ───────────────────────────────────────────────

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.input_mean) / self.input_std  # type: ignore[attr-defined]

    def denormalize_output(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.output_std + self.output_mean  # type: ignore[attr-defined]

    # ── 训练模式 ─────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_dim)
        返回: (batch, seq_len, output_dim)

        通常取最后时刻 output[:, -1, :] 作为预测值，
        或对全序列计算 loss（教师强制训练）。
        """
        x = self.normalize_input(x)
        h = x
        for lstm in self.lstm_layers:
            h, _ = lstm(h)
            h = self.inter_dropout(h)

        if self.attention is not None:
            h = self.attention(h)

        out = self.output_proj(h)
        return self.denormalize_output(out)

    # ── 推理模式（FMU 每步调用）──────────────────────────────────

    def init_inference_state(self, device: torch.device) -> InferenceState:
        """FMU 初始化时调用一次，返回零状态"""
        h_list, c_list = [], []
        for lstm in self.lstm_layers:
            h_list.append(torch.zeros(1, 1, lstm.hidden_size, device=device))
            c_list.append(torch.zeros(1, 1, lstm.hidden_size, device=device))
        kv_cache = torch.zeros(
            1, 0, self.config.hidden_dims[-1], device=device
        )
        return InferenceState(h=h_list, c=c_list, kv_cache=kv_cache)

    def step(
        self,
        x_t: torch.Tensor,
        state: InferenceState,
    ) -> _typing.Tuple[torch.Tensor, InferenceState]:
        """
        FMU 每个时间步调用。

        x_t:   (1, input_dim)  当前时刻单步输入
        state: 上一步返回的 InferenceState

        返回: (y_t, new_state)
              y_t: (1, output_dim) 当前时刻预测
        """
        x = self.normalize_input(x_t)
        h = x.unsqueeze(1)  # (1, 1, input_dim)

        new_h_list, new_c_list = [], []
        for i, lstm in enumerate(self.lstm_layers):
            h, (new_h, new_c) = lstm(h, (state.h[i], state.c[i]))
            h = self.inter_dropout(h)
            new_h_list.append(new_h)
            new_c_list.append(new_c)

        # Phase 2：带 KV 缓存的注意力（Phase 1 跳过）
        new_cache = state.kv_cache
        if self.attention is not None:
            new_cache = torch.cat([state.kv_cache, h], dim=1)
            if new_cache.shape[1] > self.config.seq_len:
                new_cache = new_cache[:, -self.config.seq_len :, :]
            h_final = self.attention(new_cache)[:, -1:, :]  # (1, 1, last_hidden)
        else:
            h_final = h  # (1, 1, last_hidden)

        y_t = self.output_proj(h_final[:, 0, :])  # (1, output_dim)
        y_t = self.denormalize_output(y_t)

        new_state = InferenceState(
            h=new_h_list,
            c=new_c_list,
            kv_cache=new_cache,
        )
        return y_t, new_state

    # ── 工具方法 ─────────────────────────────────────────────────

    def compute_normalization_stats(
        self, dataloader: torch.utils.data.DataLoader
    ) -> _typing.Dict[str, _typing.List[float]]:
        """
        从训练数据计算归一化统计量。
        训练前调用，结果写回 config.input_mean 等字段后重新实例化模型。

        用法：
            stats = model.compute_normalization_stats(train_loader)
            config.input_mean = stats['input_mean']
            config.input_std  = stats['input_std']
            config.output_mean = stats['output_mean']
            config.output_std  = stats['output_std']
            model = LSTMBlackbox(config)
        """
        all_x, all_y = [], []
        for x, y in dataloader:
            all_x.append(x.reshape(-1, self.config.input_dim))
            all_y.append(y.reshape(-1, self.config.output_dim))
        X = torch.cat(all_x, dim=0)
        Y = torch.cat(all_y, dim=0)
        return {
            "input_mean": X.mean(dim=0).tolist(),
            "input_std": X.std(dim=0).clamp(min=1e-8).tolist(),
            "output_mean": Y.mean(dim=0).tolist(),
            "output_std": Y.std(dim=0).clamp(min=1e-8).tolist(),
        }
