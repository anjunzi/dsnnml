# dsnnml/models/pinn_framework.py
"""
物理约束框架（PINN Wrapper）

用法：
    base_model = LSTMBlackbox(config)
    constraints = [
        TemperatureBoundConstraint(T4_idx=2, T3_idx=4),
        ThrustMonotonicityConstraint(F_idx=0, Wf_idx=2),
        MassConservationConstraint(Wf_idx=2),
    ]
    pinn = PINNConstraintFramework(base_model, constraints)

    # 训练时
    loss, breakdown = pinn.compute_loss(x, y_true)

    # 推理时（直接走 base_model，不经过约束计算）
    y_pred = pinn(x)                  # forward()
    y_t, state = pinn.step(x_t, state)  # FMU 单步

约束两类：
  AlgebraicConstraint：代数约束，不需要自动微分（黑匣常用）
  PDEConstraint：      微分方程残差，需要 x.requires_grad=True（三维代理用）
"""

from __future__ import annotations

import logging
import typing as _typing
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 约束基类
# ─────────────────────────────────────────────────────────────────

class PhysicalConstraint(ABC):
    """物理约束基类，所有约束继承此类。"""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def residual(
        self,
        y_pred: torch.Tensor,
        x: torch.Tensor,
        model: nn.Module,
    ) -> torch.Tensor:
        """
        计算约束残差（标量张量）。
        y_pred: 模型输出
        x:      模型输入
        model:  PDEConstraint 需要对输入求导时使用
        """
        ...


class AlgebraicConstraint(PhysicalConstraint, ABC):
    """代数约束：不涉及微分，直接由输入/输出计算残差。"""


class PDEConstraint(PhysicalConstraint, ABC):
    """PDE 约束：需要 x.requires_grad=True，通过自动微分计算偏导。"""


# ─────────────────────────────────────────────────────────────────
# 零维黑匣代数约束实现
# ─────────────────────────────────────────────────────────────────

class TemperatureBoundConstraint(AlgebraicConstraint):
    """
    T4 > T3 + margin：燃烧室出口温度必须高于压气机出口温度。

    T4_idx: y_pred 中 T4 的列索引（默认 2）
    T3_idx: x      中 T3 的列索引（默认 4）
    margin_K: 物理上最小温升余量（默认 50K）
    """

    def __init__(self, T4_idx: int = 2, T3_idx: int = 4, margin_K: float = 50.0):
        self.T4_idx = T4_idx
        self.T3_idx = T3_idx
        self.margin_K = margin_K

    @property
    def name(self) -> str:
        return "temperature_bound"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        # 支持 (batch, seq_len, dim) 和 (batch, dim) 两种形状
        T3 = x[..., self.T3_idx]
        T4 = y_pred[..., self.T4_idx]
        violation = torch.relu(T3 + self.margin_K - T4)
        return violation.mean()


class ThrustMonotonicityConstraint(AlgebraicConstraint):
    """
    稳态下推力随燃油流量单调递增。
    通过 batch 内排序后检查相邻对的偏序关系实现。

    F_idx:  y_pred 中 F 的列索引（默认 0）
    Wf_idx: x      中 Wf 的列索引（默认 2）
    """

    def __init__(self, F_idx: int = 0, Wf_idx: int = 2):
        self.F_idx = F_idx
        self.Wf_idx = Wf_idx

    @property
    def name(self) -> str:
        return "thrust_monotonicity"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        # 取序列最后一步（稳态特征）
        if y_pred.dim() == 3:
            F = y_pred[:, -1, self.F_idx]
            Wf = x[:, -1, self.Wf_idx]
        else:
            F = y_pred[:, self.F_idx]
            Wf = x[:, self.Wf_idx]

        if F.shape[0] < 2:
            return torch.tensor(0.0, device=y_pred.device)

        sorted_idx = torch.argsort(Wf)
        F_sorted = F[sorted_idx]
        violation = torch.relu(F_sorted[:-1] - F_sorted[1:])
        return violation.mean()


class MassConservationConstraint(AlgebraicConstraint):
    """
    发动机质量守恒：燃油流量不能为负（最基础的质量约束）。
    若模型输出包含出口流量，可进一步做进出口守恒校验。

    Wf_idx:       x 中 Wf 的列索引
    W_inlet_idx:  x 中进口空气流量的列索引（可选）
    W_outlet_idx: y_pred 中出口流量的列索引（可选）
    """

    def __init__(
        self,
        Wf_idx: int = 2,
        W_inlet_idx: _typing.Union[int, None] = None,
        W_outlet_idx: _typing.Union[int, None] = None,
    ):
        self.Wf_idx = Wf_idx
        self.W_inlet_idx = W_inlet_idx
        self.W_outlet_idx = W_outlet_idx

    @property
    def name(self) -> str:
        return "mass_conservation"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        if self.W_inlet_idx is None or self.W_outlet_idx is None:
            # 简化版：燃油流量不能为负
            Wf = x[..., self.Wf_idx]
            return torch.relu(-Wf).mean()
        # 严格版：进出口守恒
        W_in = x[..., self.W_inlet_idx] + x[..., self.Wf_idx]
        W_out = y_pred[..., self.W_outlet_idx]
        return ((W_in - W_out) ** 2).mean()


class SFCConsistencyConstraint(AlgebraicConstraint):
    """
    单位耗油率定义一致性：F · SFC = Wf（稳态守恒型代数恒等式）。

    SFC ≡ Wf / F 是单位耗油率的物理定义。模型用两个独立输出头分别回归
    F 和 SFC，纯数据损失不保证二者乘积等于燃油流量 Wf，会留下 ~1% 的不一致。
    本约束直接耦合两个输出头，把相对残差压到目标 ≤ 1e-3。

    两种形式：
      log_space=False（默认，用于评估上报）：相对残差 mean(|F·SFC - Wf| / |Wf|)，
        量纲无关、物理可解释，可直接与 1e-3 比较。
      log_space=True（用于训练惩罚）：mean(|log(F·SFC) - log(Wf)|)。
        小偏差时 ≈ 相对残差，但对 F、SFC 两个输出头的**相对梯度均衡**
        （∂r/∂F·F 与 ∂r/∂SFC·SFC 同量级），避免软惩罚只扭曲单个头而拖垮 R²。

    注：仅在稳态/准定常下成立（过渡态 SFC 各自惯性弛豫时恒等式不严格）。

    F_idx:  y_pred 中 F 的列索引（默认 0）
    SFC_idx: y_pred 中 SFC 的列索引（默认 1）
    Wf_idx: x      中 Wf 的列索引（默认 2）
    """

    def __init__(
        self, F_idx: int = 0, SFC_idx: int = 1, Wf_idx: int = 2,
        eps: float = 1e-6, log_space: bool = False,
    ):
        self.F_idx = F_idx
        self.SFC_idx = SFC_idx
        self.Wf_idx = Wf_idx
        self.eps = eps
        self.log_space = log_space

    @property
    def name(self) -> str:
        return "sfc_consistency"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        F = y_pred[..., self.F_idx]
        SFC = y_pred[..., self.SFC_idx]
        Wf = x[..., self.Wf_idx]
        if self.log_space:
            prod = (F * SFC).abs() + self.eps
            return (torch.log(prod) - torch.log(Wf.abs() + self.eps)).abs().mean()
        rel = (F * SFC - Wf).abs() / (Wf.abs() + self.eps)
        return rel.mean()


class EnergyBalanceConstraint(AlgebraicConstraint):
    """发动机稳态燃烧室能量守恒（三大守恒之能量，0 维黑匣形式）。

    能量守恒在发动机这个 0 维热力系统上最为清晰：燃油化学能的释放率应等于燃气焓流的
    升高率（稳态）：
        Wf · LHV · η_b  ≈  W_air · cp · (T4 − T3)
    左端为燃油能量输入率，右端为流过燃烧室的气体焓升率。本约束有两种形态：

    严格版（提供进口空气流量 W_air_idx）：相对能量平衡残差
        rel = |Wf·LHV·η_b − W_air·cp·(T4−T3)| / (|W_air·cp·(T4−T3)| + eps)
      量纲无关、可直接与 1e-3 比较；当数据含 W_air 时为真正的能量守恒等式。

    简化版（默认，W_air_idx=None）：由能量平衡反解的「隐含油气比」物理带约束
        FAR_implied = cp·(T4 − T3) / (LHV·η_b)
        residual = ⟨ relu(FAR_min − FAR_implied) + relu(FAR_implied − FAR_max) ⟩
      即「温升所隐含的燃油能量必须落在物理可行区间」——温升过小=未点火/在冷却（违反能量
      释放），过大=超过当量比上限。**与 temperature_bound 互补**：后者只管 T4>T3+裕度
      （符号），本约束管能量释放的**量级**（cp·ΔT 与燃油热值的一致性），二者不重叠。

    常数默认取航空煤油典型值（可配置）：cp_eff=1100 J/(kg·K)（燃气）、LHV=42.8e6 J/kg、
    η_b=0.98、FAR∈[0.005, 0.04]。注：仅在稳态/准定常下严格（过渡态有蓄热项）。

    T4_idx:    y_pred 中 T4 的列索引（默认 2）
    T3_idx:    x      中 T3 的列索引（默认 4）
    Wf_idx:    x      中 Wf 的列索引（默认 2，仅严格版用）
    W_air_idx: x      中进口空气流量的列索引（可选；给定则启用严格版）
    """

    def __init__(
        self,
        T4_idx: int = 2,
        T3_idx: int = 4,
        Wf_idx: int = 2,
        W_air_idx: _typing.Union[int, None] = None,
        cp: float = 1100.0,
        lhv: float = 42.8e6,
        eta_b: float = 0.98,
        far_min: float = 0.005,
        far_max: float = 0.04,
        eps: float = 1e-6,
    ):
        self.T4_idx = T4_idx
        self.T3_idx = T3_idx
        self.Wf_idx = Wf_idx
        self.W_air_idx = W_air_idx
        self.cp = cp
        self.lhv = lhv
        self.eta_b = eta_b
        self.far_min = far_min
        self.far_max = far_max
        self.eps = eps

    @property
    def name(self) -> str:
        return "energy_conservation"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        T4 = y_pred[..., self.T4_idx]
        T3 = x[..., self.T3_idx]
        dH = self.cp * (T4 - T3)                       # 焓升 cp·ΔT
        if self.W_air_idx is not None:
            # 严格版：相对能量平衡残差
            Wf = x[..., self.Wf_idx]
            W_air = x[..., self.W_air_idx]
            q_release = Wf * self.lhv * self.eta_b
            q_absorb = W_air * dH
            return ((q_release - q_absorb).abs() / (q_absorb.abs() + self.eps)).mean()
        # 简化版：隐含油气比物理带约束
        far = dH / (self.lhv * self.eta_b + self.eps)
        below = torch.relu(self.far_min - far)
        above = torch.relu(far - self.far_max)
        return (below + above).mean()


# ─────────────────────────────────────────────────────────────────
# 三维代理（AIP 畸变场）空间守恒约束
# ─────────────────────────────────────────────────────────────────
#
# 与零维黑匣的代数约束不同，这里 y_pred 是**重建的畸变场** φ (B, N)（GNN.reconstruct
# 的输出，N=n_rings×n_sectors），约束是离散化的空间守恒残差，用环面拓扑的几何量
# （面积权重 a_i、行归一化邻接 Â）从场本身算出，无需自动微分、无需外部目标。
#
# 用法（直接在训练循环里对重建场调用，不经 base_model(x)=系数 的路径）：
#     field = gnn.reconstruct(cond)            # (B, N)
#     r_mass = mass_c.residual(field, cond, gnn)
#     r_mom  = mom_c.residual(field, cond, gnn)
#     loss = data_loss + w_mass*r_mass + w_mom*r_mom

class DistortionMassConservationConstraint(PDEConstraint):
    """AIP 畸变场质量守恒：面积加权净偏差为零。

    畸变（偏差）场按定义是相对进气面**质量流量加权平均**的偏差，其面积加权积分恒为零：
        r = ⟨ ( Σ_i a_i φ_i / Σ_i a_i )² ⟩_batch
    a_i ∝ 环带面积（∝ 半径，见 distortion_data.area_weights）。对干净偏差场严格成立，
    不与数据相争；POD 子空间天然近似保持（基向量面积加权均值≈0），故作为**守恒性
    验证项**：训练中维持 ≤1e-3，确保代理不破坏守恒。
    """

    def __init__(self, area_weights: torch.Tensor):
        a = area_weights.flatten()
        self._a = a / a.sum()

    @property
    def name(self) -> str:
        return "mass_conservation"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        a = self._a.to(device=y_pred.device, dtype=y_pred.dtype)
        net = (y_pred * a).sum(dim=-1)              # (B,) 面积加权净偏差
        return (net ** 2).mean()


class DistortionMomentumSmoothnessConstraint(PDEConstraint):
    """AIP 畸变场动量守恒：黏性动量扩散诱导的图拉普拉斯平滑残差。

    黏性动量扩散使总压场在环面拓扑上光滑；节点对其邻域均值的偏离即离散扩散算子
    (I−Â)φ 的残差。用与 GNN 同款的行归一化邻接 Â（设计期常量），面积加权后取均方：
        r = ⟨ Σ_i a_i · ((I−Â)φ)_i² ⟩_batch ,   (Âφ)_i = Σ_j Â_ij φ_j
    干净畸变场光滑、残差小；该约束抑制噪声诱导的高频粗糙度——对**干净真值场**的
    泛化不退化（常反升）。这是物理正则带来泛化增益的主力项。
    """

    def __init__(self, adjacency: torch.Tensor, area_weights: torch.Tensor):
        self._adj = adjacency
        a = area_weights.flatten()
        self._a = a / a.sum()

    @property
    def name(self) -> str:
        return "momentum_conservation"

    def residual(self, y_pred, x, model) -> torch.Tensor:
        adj = self._adj.to(device=y_pred.device, dtype=y_pred.dtype)
        a = self._a.to(device=y_pred.device, dtype=y_pred.dtype)
        lap = y_pred - torch.matmul(y_pred, adj.t())   # (B,N): (I−Â)φ
        return (a * lap.pow(2)).sum(dim=-1).mean()


# ─────────────────────────────────────────────────────────────────
# GradNorm 自适应权重策略
# ─────────────────────────────────────────────────────────────────

class GradNormWeightStrategy:
    """
    GradNorm：根据各损失项的梯度范数动态调整权重，
    防止某一项主导梯度更新。

    Ref: Chen et al., "GradNorm: Gradient Normalization for
         Adaptive Loss Balancing in Deep Multitask Networks", ICML 2018
    """

    def __init__(self, alpha: float = 1.5):
        self.alpha = alpha
        self.initial_losses: _typing.Dict[str, float] = {}

    def update_weights(
        self,
        log_weights: nn.ParameterDict,
        losses: _typing.Dict[str, torch.Tensor],
        shared_params: _typing.List[nn.Parameter],
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """
        在每个 training step 的 backward 之后调用。
        单独更新权重，不影响模型参数的梯度。
        """
        names = list(losses.keys())
        if not names:
            return

        weights = {n: torch.exp(log_weights[n]) for n in names}

        # 记录初始 loss（第一次调用时）
        for n in names:
            if n not in self.initial_losses:
                self.initial_losses[n] = max(losses[n].item(), 1e-8)

        # 计算各任务梯度范数
        grad_norms: _typing.Dict[str, torch.Tensor] = {}
        for n in names:
            weighted_loss = weights[n] * losses[n]
            grads = torch.autograd.grad(
                weighted_loss, shared_params,
                retain_graph=True,
                allow_unused=True,
            )
            valid_grads = [g for g in grads if g is not None]
            if valid_grads:
                grad_norms[n] = torch.stack(
                    [g.norm() for g in valid_grads]
                ).mean()
            else:
                grad_norms[n] = torch.tensor(1.0, device=weighted_loss.device)

        mean_norm = torch.stack(list(grad_norms.values())).mean().detach()

        loss_ratios = {
            n: losses[n].item() / self.initial_losses[n] for n in names
        }
        mean_ratio = max(sum(loss_ratios.values()) / len(loss_ratios), 1e-8)

        optimizer.zero_grad()
        gradnorm_loss = sum(
            torch.abs(
                grad_norms[n]
                - mean_norm * (loss_ratios[n] / mean_ratio) ** self.alpha
            )
            for n in names
        )
        gradnorm_loss.backward()  # type: ignore[union-attr]
        optimizer.step()

        # 归一化权重（保持期望总权重不变）
        with torch.no_grad():
            total_w = sum(torch.exp(log_weights[n]) for n in names)
            for n in names:
                log_weights[n].data = torch.log(
                    torch.exp(log_weights[n]) / total_w * len(names)
                )


# ─────────────────────────────────────────────────────────────────
# ReLoBRaLo 自适应权重策略
# ─────────────────────────────────────────────────────────────────

class ReLoBRaLoWeightStrategy:
    """ReLoBRaLo：带随机回看的相对损失平衡（Relative Loss Balancing with Random Lookback）。

    方案 5.3.4：在高度非线性 PDE 上比 GradNorm 更稳。**只用损失值、不需额外反传**（GradNorm
    每步要对各项再算梯度范数），因此更快、对刚性多物理场更稳。每步把"平衡权重"在
    「上一步参照」与「初始步参照」之间按伯努利随机回看混合，再与历史 EMA 融合：

        λ_i^bal(t; t′) = m · softmax_i( L_i(t) / (τ · L_i(t′)) )           （相对落后越多权重越大）
        ρ ~ Bernoulli(E[ρ])                                              （随机回看：1=续用历史, 0=回看初始）
        λ_i(t) = α·[ ρ·λ_i(t−1) + (1−ρ)·λ_i^bal(t;0) ] + (1−α)·λ_i^bal(t;t−1)

    m=损失项数，τ=温度，α=EMA 保留系数。权重直接写入 log_weights（无梯度），不接主优化器。

    Ref: Bischof & Kraus, "Multi-Objective Loss Balancing for Physics-Informed Deep Learning", 2021.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        alpha: float = 0.9,
        rho: float = 0.99,
        eps: float = 1e-8,
        seed: int = 0,
    ):
        self.temperature = temperature
        self.alpha = alpha
        self.rho = rho
        self.eps = eps
        self._gen = torch.Generator().manual_seed(seed)
        self.initial_losses: _typing.Dict[str, float] = {}
        self.prev_losses: _typing.Dict[str, float] = {}
        self.prev_lambda: _typing.Dict[str, float] = {}

    def _balanced(self, losses: _typing.Dict[str, float], ref: _typing.Dict[str, float],
                  names: _typing.List[str], m: int) -> _typing.Dict[str, float]:
        # m·softmax_i( L_i / (τ·L_ref_i) )
        scores = torch.tensor(
            [losses[n] / (self.temperature * max(ref[n], self.eps)) for n in names]
        )
        sm = torch.softmax(scores, dim=0) * m
        return {n: float(sm[i]) for i, n in enumerate(names)}

    def compute_weights(
        self, losses: _typing.Dict[str, _typing.Union[torch.Tensor, float]]
    ) -> _typing.Dict[str, float]:
        """ReLoBRaLo 核心：由各项损失值算出权重 dict（纯函数，不碰 Parameter）。

        通用——既供 `PINNConstraintFramework`（约束+data），也供独立 PINN（如 1D 热传导
        基准的 pde/ic/bc 三项）。首次调用记初始损失并返回全 1。
        """
        vals = {n: (float(v.detach()) if torch.is_tensor(v) else float(v))
                for n, v in losses.items()}
        names = list(vals.keys())
        m = len(names)
        if m == 0:
            return {}

        if not self.initial_losses:
            self.initial_losses = dict(vals)
            self.prev_losses = dict(vals)
            self.prev_lambda = {n: 1.0 for n in names}
            return {n: 1.0 for n in names}

        bal_prev = self._balanced(vals, self.prev_losses, names, m)
        bal_init = self._balanced(vals, self.initial_losses, names, m)
        rho_t = float(torch.bernoulli(torch.tensor(self.rho), generator=self._gen))

        new_lambda: _typing.Dict[str, float] = {}
        for n in names:
            hist = rho_t * self.prev_lambda.get(n, 1.0) + (1 - rho_t) * bal_init[n]
            lam = max(self.alpha * hist + (1 - self.alpha) * bal_prev[n], self.eps)
            new_lambda[n] = lam

        self.prev_losses = dict(vals)
        self.prev_lambda = new_lambda
        return new_lambda

    def update_weights(
        self,
        log_weights: nn.ParameterDict,
        log_weight_data: nn.Parameter,
        losses: _typing.Dict[str, _typing.Union[torch.Tensor, float]],
    ) -> None:
        """框架适配器：算权重并写入 log_weights / log_weight_data（含 data 项）。

        losses 须含每个约束名 + "data" 的损失值（张量或 float 均可）。
        """
        weights = self.compute_weights(losses)
        if not weights:
            return
        params = {**{n: log_weights[n] for n in log_weights}, "data": log_weight_data}
        with torch.no_grad():
            for n, lam in weights.items():
                if n in params:
                    params[n].data = torch.log(
                        torch.tensor(lam, dtype=params[n].dtype, device=params[n].device)
                    )


# ─────────────────────────────────────────────────────────────────
# PINN 包装器配置
# ─────────────────────────────────────────────────────────────────

@dataclass
class PINNConfig:
    enabled: bool = True
    equations: _typing.List[str] = field(default_factory=list)
    weight_strategy: str = "gradnorm"   # "gradnorm" | "relobralo" | "fixed"
    fixed_weights: _typing.Dict[str, float] = field(default_factory=dict)
    lambda_data: float = 1.0


# ─────────────────────────────────────────────────────────────────
# PINN 主体
# ─────────────────────────────────────────────────────────────────

class PINNConstraintFramework(nn.Module):
    """
    物理约束包装器：将 base_model 包装为带物理约束的训练模型。

    推理时直接走 base_model，约束只在训练阶段的 compute_loss() 中生效，
    不影响 ONNX 导出和 FMU 封装的图结构。
    """

    def __init__(
        self,
        base_model: nn.Module,
        constraints: _typing.List[PhysicalConstraint],
        config: _typing.Union[PINNConfig, None] = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.constraints = constraints
        self.config = config or PINNConfig()

        # 每个约束 + 数据损失各一个可学习 log 权重（0 维标量，保证总损失为标量）
        self.log_weights = nn.ParameterDict({
            c.name: nn.Parameter(torch.zeros(()))
            for c in constraints
        })
        self.log_weight_data = nn.Parameter(torch.zeros(()))

        self.gradnorm = None
        self.relobralo = None
        if self.config.weight_strategy == "gradnorm":
            self.gradnorm = GradNormWeightStrategy()
        elif self.config.weight_strategy == "relobralo":
            self.relobralo = ReLoBRaLoWeightStrategy()

    # ── 推理（与 base_model 等价）────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)

    def step(self, x_t: torch.Tensor, state):  # type: ignore[override]
        """代理 base_model.step()，供训练循环统一调用"""
        return self.base_model.step(x_t, state)  # type: ignore[attr-defined]

    def init_inference_state(self, device: torch.device):
        return self.base_model.init_inference_state(device)  # type: ignore[attr-defined]

    # ── 训练（带约束的 loss）─────────────────────────────────────

    def _weight(self, name: str, learnable: nn.Parameter):
        """
        解析某一损失项的权重。
          fixed   策略：取 config.fixed_weights[name]（缺省 1.0）的常量，不参与梯度。
          gradnorm策略：取 exp(可学习 log 权重)，由 GradNorm 单独优化器更新。
        注意：fixed 模式下绝不能让可学习权重接入主优化器，否则会被梯度下降推到 0
        （权重越小总损失越小）而使约束失效。
        """
        if self.config.weight_strategy == "fixed":
            return self.config.fixed_weights.get(name, 1.0)
        return torch.exp(learnable)

    def compute_loss(
        self,
        x: torch.Tensor,
        y_true: torch.Tensor,
        data_criterion: _typing.Union[nn.Module, None] = None,
    ) -> _typing.Tuple[torch.Tensor, _typing.Dict[str, float]]:
        """
        计算总损失 = 加权数据损失 + 加权物理约束损失。

        训练循环中替换普通的 loss = criterion(y_pred, y_true)：
            loss, breakdown = pinn.compute_loss(x, y_true)
            loss.backward()

        Returns:
            total_loss: 标量，用于 backward
            breakdown:  各损失项和权重的 float 字典，用于日志记录
        """
        if data_criterion is None:
            data_criterion = nn.MSELoss()

        y_pred = self.base_model(x)

        def _w_val(w) -> float:
            return float(w.detach()) if torch.is_tensor(w) else float(w)

        w_data = self._weight("data", self.log_weight_data)
        loss_data = data_criterion(y_pred, y_true)

        breakdown: _typing.Dict[str, float] = {
            "loss_data": loss_data.item(),
            "weight_data": _w_val(w_data),
        }

        total = w_data * loss_data
        for c in self.constraints:
            w = self._weight(c.name, self.log_weights[c.name])
            r = c.residual(y_pred, x, self.base_model)
            total = total + w * r
            breakdown[f"loss_{c.name}"] = r.item()
            breakdown[f"weight_{c.name}"] = _w_val(w)

        breakdown["loss_total"] = total.item()
        return total, breakdown

    def update_loss_weights(self, breakdown: _typing.Dict[str, float]) -> None:
        """ReLoBRaLo 策略下，每步 backward 后用 breakdown 里的损失值更新权重。

        gradnorm 策略请改用 `self.gradnorm.update_weights(...)`（需 shared_params/optimizer）；
        fixed 策略无需调用。breakdown 来自 `compute_loss` 的第二个返回值。
        """
        if self.relobralo is None:
            return
        losses: _typing.Dict[str, float] = {"data": breakdown["loss_data"]}
        for c in self.constraints:
            key = f"loss_{c.name}"
            if key in breakdown:
                losses[c.name] = breakdown[key]
        self.relobralo.update_weights(self.log_weights, self.log_weight_data, losses)

    def get_weight_optimizer_params(self) -> _typing.List[nn.Parameter]:
        """
        返回权重参数列表，供 GradNorm 专用优化器使用。

        训练时需要两个优化器：
          model_optimizer  = AdamW(base_model.parameters())
          weight_optimizer = Adam(pinn.get_weight_optimizer_params())
        """
        return list(self.log_weights.values()) + [self.log_weight_data]
