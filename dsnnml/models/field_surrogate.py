# dsnnml/models/field_surrogate.py
"""三维降维时序代理 —— 前室/试验舱的 POD+LSTM+RBF 组合代理（方案 5.1 / 表6-1）。

方案两大交付目标之一：把百万级 CFD 全阶场降为「模态系数时序」，在线实时重建发动机进口
面矩阵。本组件是**三个已有机制组件的组合**（非重造）：

    cond(t) ─[LSTM]→ 模态系数 ĉ(t) ─[POD.decode]→ 粗网格场 ─[RBF.lift]→ 稠密面矩阵(t)
      边界条件时序      r 维（r≪D）        D_coarse 维            D_dense 维（IF-01）

  · LSTM（复用 `LSTMBlackbox`）：在 r 维**模态系数空间**学时序动态（转子/热惯性滞后），
    带 h/c 显式状态，支持 FMU 逐步 `step`；
  · POD（`reduction.PODReducer`）：离线 SVD 把场快照压成 r 个系数，`decode` 重建粗网格场；
  · RBF（`reduction.RBFLifter`）：把粗网格场升维到稠密 CFD 面矩阵，烘焙线性算子、纯 matmul。

在线全链 = LSTM + 两次 matmul，**ONNX 友好**、契合 FMU p99<500µs；离线 `assemble` 拟合 POD/RBF
并搭好待训 LSTM。训练在系数空间监督（目标 = `POD.encode(粗网格场)`），与 0 维黑匣同款训练循环。

骨架阶段：结构/链路/导出齐备，精度验收（稳态<2%、过渡<5%、σ<1%）待真实 CFD 快照。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn

from .lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from .reduction import PODReducer, RBFLifter


@dataclass
class FieldSurrogateConfig:
    cond_dim: int                            # 边界条件维（前室进口 T/P 等）
    pod_modes: int                           # 模态系数数 r
    coarse_dim: int                          # POD 粗网格场维 D_coarse（= RBF 源）
    dense_dim: int                           # 稠密面矩阵维 D_dense（= RBF 目标）
    coord_dim: int                           # 坐标维（2=环面 / 3=空间）
    n_vars: int = 1                          # 每节点界面变量数（口径甲：4=Pt/Tt/W/α）
    hidden_dims: _typing.List[int] = field(default_factory=lambda: [256, 128, 64])
    seq_len: int = 200
    dropout: float = 0.1
    cond_variables: _typing.List[str] = field(default_factory=list)
    field_variables: _typing.List[str] = field(default_factory=list)


class FieldSurrogateReport(NamedTuple):
    cond_dim: int
    pod_modes: int
    coarse_dim: int
    dense_dim: int
    n_snapshots: int
    pod_energy_captured: float
    rbf_loocv_error: float


class FieldSurrogate(nn.Module):
    """POD+LSTM+RBF 三维时序代理（cond 时序 → 稠密面矩阵时序）。

    子模块：lstm(LSTMBlackbox, 输出 r 系数) / pod(PODReducer) / rbf(RBFLifter)。
    """

    def __init__(self, config: FieldSurrogateConfig, pod: PODReducer, rbf: RBFLifter):
        super().__init__()
        # POD 在「节点×变量」扁平场上降维（场维 = RBF 空间节点数 × n_vars）；RBF 只做空间升维
        if pod.config.field_dim != rbf.config.source_dim * config.n_vars:
            raise ValueError(
                f"POD 场维 {pod.config.field_dim} ≠ RBF 源节点 {rbf.config.source_dim} × n_vars {config.n_vars}"
            )
        if pod.config.n_modes != config.pod_modes:
            raise ValueError("pod_modes 与 POD 拟合结果不一致")
        self.config = config
        self.lstm = LSTMBlackbox(LSTMBlackboxConfig(
            input_dim=config.cond_dim,
            output_dim=config.pod_modes,
            input_variables=list(config.cond_variables),
            output_variables=[f"mode_{i}" for i in range(config.pod_modes)],
            hidden_dims=list(config.hidden_dims),
            seq_len=config.seq_len,
            dropout=config.dropout,
        ))
        self.pod = pod
        self.rbf = rbf

    # ── 离线装配：拟合 POD/RBF + 搭待训 LSTM ─────────────────────
    @classmethod
    def assemble(
        cls,
        snapshots: torch.Tensor,
        coarse_coords: torch.Tensor,
        dense_coords: torch.Tensor,
        *,
        cond_dim: int,
        n_vars: int = 1,
        n_modes: _typing.Union[int, None] = None,
        energy_threshold: float = 0.99,
        hidden_dims: _typing.Union[_typing.List[int], None] = None,
        seq_len: int = 200,
        dropout: float = 0.1,
        rbf_use_samples: bool = True,
        cond_variables: _typing.Union[_typing.List[str], None] = None,
        field_variables: _typing.Union[_typing.List[str], None] = None,
    ) -> _typing.Tuple[FieldSurrogate, FieldSurrogateReport]:
        """一站式装配：fit POD（粗网格场快照）→ fit RBF（粗→稠密）→ 搭 LSTM。

        snapshots: (N, S_nodes·n_vars) 粗网格场快照（node-major 扁平：节点 0 的各变量相邻）；
        coarse_coords: (S_nodes, d)；dense_coords: (G_nodes, d)。n_vars=每节点界面变量数（口径甲=4）。
        """
        s_nodes = coarse_coords.shape[0]
        pod, pod_rep = PODReducer.fit(
            snapshots, n_modes=n_modes, energy_threshold=energy_threshold,
            field_variables=field_variables,
        )
        if pod.config.field_dim != s_nodes * n_vars:
            raise ValueError(
                f"快照场维 {pod.config.field_dim} ≠ 粗节点 {s_nodes} × n_vars {n_vars}"
            )
        # RBF 只做空间升维：多变量时把每通道空间场拆为独立样本喂 LOOCV
        rbf_samples = None
        if rbf_use_samples:
            rbf_samples = snapshots if n_vars == 1 else \
                snapshots.reshape(-1, s_nodes, n_vars).permute(0, 2, 1).reshape(-1, s_nodes)
        rbf, rbf_rep = RBFLifter.fit(
            coarse_coords, dense_coords, samples=rbf_samples,
            field_variables=field_variables,
        )
        cfg = FieldSurrogateConfig(
            cond_dim=cond_dim,
            pod_modes=pod.config.n_modes,
            coarse_dim=pod.config.field_dim,
            dense_dim=rbf.config.target_dim * n_vars,
            coord_dim=coarse_coords.shape[1],
            n_vars=n_vars,
            hidden_dims=hidden_dims or [256, 128, 64],
            seq_len=seq_len, dropout=dropout,
            cond_variables=list(cond_variables or []),
            field_variables=list(field_variables or []),
        )
        model = cls(cfg, pod, rbf)
        report = FieldSurrogateReport(
            cond_dim=cond_dim, pod_modes=pod.config.n_modes,
            coarse_dim=pod.config.field_dim, dense_dim=cfg.dense_dim,
            n_snapshots=pod_rep.n_snapshots,
            pod_energy_captured=pod_rep.energy_captured,
            rbf_loocv_error=rbf_rep.loocv_error,
        )
        return model, report

    # ── 训练（模态系数空间）─────────────────────────────────────
    def forward(self, cond_seq: torch.Tensor) -> torch.Tensor:
        """cond 时序 → 模态系数时序。(B,T,cond_dim) → (B,T,r)。训练对 encode 目标算 loss。"""
        return self.lstm(cond_seq)

    def encode_field(self, coarse_field: torch.Tensor) -> torch.Tensor:
        """粗网格场 → 模态系数（训练目标）。(...,D_coarse) → (...,r)。"""
        return self.pod.encode(coarse_field)

    # ── 在线重建（全链，ONNX 友好）──────────────────────────────
    def _lift(self, coarse: torch.Tensor) -> torch.Tensor:
        """粗场 → 稠密面矩阵（扁平）。n_vars=1 走纯空间 lift；>1 按通道 lift_channels。"""
        if self.config.n_vars == 1:
            return self.rbf.lift(coarse)                     # (..., G)
        *lead, _ = coarse.shape
        s, v = self.rbf.config.source_dim, self.config.n_vars
        ch = self.rbf.lift_channels(coarse.reshape(*lead, s, v))   # (..., G, V)
        return ch.reshape(*lead, self.config.dense_dim)     # (..., G·V) 扁平

    def reconstruct(self, cond_seq: torch.Tensor) -> torch.Tensor:
        """cond 时序 → 稠密面矩阵时序（扁平）。(B,T,cond_dim) → (B,T,D_dense)。"""
        coarse = self.pod.decode(self.lstm(cond_seq))        # (B,T,D_coarse)
        return self._lift(coarse)                            # (B,T,D_dense)

    def reconstruct_channels(self, cond_seq: torch.Tensor) -> torch.Tensor:
        """cond 时序 → 面矩阵 (B,T,G_nodes,n_vars)（IF-01 口径甲展开）。"""
        flat = self.reconstruct(cond_seq)
        b, t, _ = flat.shape
        return flat.reshape(b, t, self.rbf.config.target_dim, self.config.n_vars)

    # ── FMU 推理契约（有状态，逐步）─────────────────────────────
    def init_inference_state(self, device: torch.device):
        return self.lstm.init_inference_state(device)

    def step(self, cond_t: torch.Tensor, state):
        """FMU 单步：cond_t (1,cond_dim) → (dense_field_t (1,D_dense), new_state)。"""
        coeff_t, new_state = self.lstm.step(cond_t, state)   # (1,r)
        coarse = self.pod.decode(coeff_t)                    # (1,D_coarse)
        return self._lift(coarse), new_state                 # (1,D_dense)


class FieldSurrogateStepWrapper(nn.Module):
    """FieldSurrogate 的 ONNX 可导出单步图（有状态 FMU 路径，量真实延迟）。

    **复用锁定的 `ONNXStepWrapper`**（LSTM 系数步，h/c 显式 I/O），其后串 POD.decode + RBF.lift
    输出稠密面矩阵——全程静态形状、原生算子，契合 FMU 逐步实时推理。签名：
      输入：x_t(1,cond_dim), h_0,c_0,…,h_N,c_N
      输出：field_t(1,D_dense), h_0_new,c_0_new,…
    """

    def __init__(self, surrogate: FieldSurrogate):
        super().__init__()
        from ..export.step_wrapper import ONNXStepWrapper
        self.lstm_step = ONNXStepWrapper(surrogate.lstm)
        self.register_buffer("field_mean", surrogate.pod.field_mean.clone())
        self.register_buffer("basis", surrogate.pod.basis.clone())
        self.register_buffer("lift_operator", surrogate.rbf.lift_operator.clone())
        self.hidden_dims = list(surrogate.lstm.config.hidden_dims)
        self.num_layers = len(self.hidden_dims)
        self.cond_dim = surrogate.config.cond_dim
        self.dense_dim = surrogate.config.dense_dim
        self.n_vars = surrogate.config.n_vars
        self.source_dim = surrogate.rbf.config.source_dim

    def forward(self, x_t: torch.Tensor, *hc: torch.Tensor):
        coeff, *new_states = self.lstm_step(x_t, *hc)        # coeff (1,r)
        coarse = coeff @ self.basis.t() + self.field_mean    # (1,D_coarse)
        if self.n_vars == 1:
            field = coarse @ self.lift_operator.t()          # (1,D_dense)
        else:                                                # 按通道空间升维
            ch = coarse.reshape(1, self.source_dim, self.n_vars)        # (1,S,V)
            ch = (ch.transpose(-1, -2) @ self.lift_operator.t()).transpose(-1, -2)  # (1,G,V)
            field = ch.reshape(1, self.dense_dim)            # (1,G·V)
        return (field, *new_states)

    def input_names(self) -> _typing.List[str]:
        return self.lstm_step.input_names()                  # x_t,h_0,c_0,…

    def output_names(self) -> _typing.List[str]:
        names = ["field_t"]
        for i in range(self.num_layers):
            names += [f"h_{i}_new", f"c_{i}_new"]
        return names

    def dummy_inputs(self, device: torch.device = torch.device("cpu")):
        x_t = torch.randn(1, self.cond_dim, device=device)
        hc: _typing.List[torch.Tensor] = []
        for dim in self.hidden_dims:
            hc.append(torch.zeros(1, 1, dim, device=device))
            hc.append(torch.zeros(1, 1, dim, device=device))
        return (x_t, *hc)
