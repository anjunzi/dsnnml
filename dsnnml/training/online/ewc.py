# dsnnml/training/online/ewc.py
"""EWC（弹性权重巩固）—— 增量学习防灾难性遗忘（方案 6.5.4）。

黑匣模型长期运行随工况漂移微调时，朴素梯度下降会冲掉旧任务知识（灾难性遗忘）。EWC 在旧
任务上估计参数重要性（本实现为批次损失梯度平方均值，非逐样本 Fisher），新数据训练时加惩罚：
    L_total = L_new + (λ/2)·Σ_i F_i (θ_i − θ*_i)²
θ* 为旧任务收敛点（锚点）。重要参数（F 大）被强约束在锚点附近，次要参数自由适应新数据。

Ref: Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 2017.
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite
from numbers import Real

import torch
import torch.nn as nn


@dataclass
class EWCState:
    """旧任务锚点：参数快照 θ* 与对角 Fisher F（按参数名索引）。"""
    anchor: _typing.Dict[str, torch.Tensor] = field(default_factory=dict)
    fisher: _typing.Dict[str, torch.Tensor] = field(default_factory=dict)
    batches_seen: int = 0


class EWC:
    """弹性权重巩固。先 `consolidate` 在旧任务数据上估 Fisher + 存锚点，
    新任务训练每步把 `penalty()` 加到损失。

    lambda_ewc：惩罚强度 λ（越大越「记得牢」）。
    """

    CONTRACT = "ewc-batch-gradient-state-v1"

    @staticmethod
    def _validate_strength(lambda_ewc):
        if isinstance(lambda_ewc, bool) or not isinstance(lambda_ewc, Real) or not isfinite(lambda_ewc) or lambda_ewc < 0:
            raise ValueError("lambda_ewc must be a finite nonnegative real")

    def __init__(self, model: nn.Module, lambda_ewc: float = 1.0):
        self._validate_strength(lambda_ewc)
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.state = EWCState()

    def _validate_state(self, state):
        self._validate_strength(self.lambda_ewc)
        if not isinstance(state, EWCState) or type(state.batches_seen) is not int or state.batches_seen < 0:
            raise ValueError("invalid EWC state or batch count")
        if type(state.anchor) is not dict or type(state.fisher) is not dict:
            raise ValueError("EWC anchor and fisher must be dictionaries")
        params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if state.batches_seen == 0:
            if state.anchor or state.fisher:
                raise ValueError("unconsolidated EWC state must be empty")
            return params
        if not params or set(state.anchor) != set(params) or set(state.fisher) != set(params):
            raise ValueError("EWC trainable parameter names do not match")
        for name, parameter in params.items():
            for value in (state.anchor[name], state.fisher[name]):
                if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                        or not value.is_floating_point() or value.requires_grad
                        or value.shape != parameter.shape or value.dtype != parameter.dtype
                        or not torch.isfinite(value).all()):
                    raise ValueError("EWC tensor shape, dtype or values do not match")
            if (state.fisher[name] < 0).any():
                raise ValueError("EWC fisher must be nonnegative")
        return params

    def state_dict(self) -> dict:
        """独立CPU张量副本；仅内部检查点载荷，不认证旧数据或父模型来源。"""
        self._validate_state(self.state)
        return {
            "contract_id": self.CONTRACT,
            "lambda_ewc": float(self.lambda_ewc),
            "batches_seen": self.state.batches_seen,
            "anchor": {n: p.detach().cpu().clone() for n, p in self.state.anchor.items()},
            "fisher": {n: p.detach().cpu().clone() for n, p in self.state.fisher.items()},
        }

    def load_state_dict(self, payload: dict) -> None:
        """严格恢复内部张量状态；强度须匹配调用方配置，失败不覆盖现有状态。"""
        if type(payload) is not dict or set(payload) != {
            "contract_id", "lambda_ewc", "batches_seen", "anchor", "fisher"
        } or payload["contract_id"] != self.CONTRACT:
            raise ValueError("invalid EWC state contract")
        self._validate_strength(payload["lambda_ewc"])
        if payload["lambda_ewc"] != self.lambda_ewc:
            raise ValueError("EWC strength differs from configured value")
        state = EWCState(payload["anchor"], payload["fisher"], payload["batches_seen"])
        params = self._validate_state(state)
        copied = EWCState(
            {n: p.detach().to(params[n].device).clone() for n, p in state.anchor.items()},
            {n: p.detach().to(params[n].device).clone() for n, p in state.fisher.items()},
            state.batches_seen,
        )
        self.state = copied

    @torch.no_grad()
    def _snapshot_params(self) -> _typing.Dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def consolidate(
        self,
        batches,
        loss_fn,
        *,
        max_batches: _typing.Union[int, None] = None,
    ) -> EWCState:
        """在旧任务数据上估对角 Fisher 并存锚点。

        batches: 可迭代，产出 (x, y)；loss_fn: (model, x, y) → 标量损失。
        计算批次标量损失梯度平方的等权均值（非逐样本 Fisher；依赖分批与损失归约）。
        不更新参数、不写入 .grad；成功/失败均恢复各子模块原训练模式。
        loss_fn 必须为无参数/缓冲区写入副作用的可微标量损失。
        """
        if max_batches is not None and (type(max_batches) is not int or max_batches <= 0):
            raise ValueError("max_batches must be a positive integer")
        params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        if not params:
            raise ValueError("EWC requires trainable parameters")
        if any(not torch.isfinite(p).all() for p in params.values()):
            raise ValueError("EWC parameters must be finite")
        anchor = self._snapshot_params()
        fisher = {n: torch.zeros_like(p) for n, p in params.items()}
        n_seen = 0
        modes = [(module, module.training) for module in self.model.modules()]
        try:
            self.model.eval()
            selected = batches if max_batches is None else islice(batches, max_batches)
            with torch.enable_grad():
                for x, y in selected:
                    loss = loss_fn(self.model, x, y)
                    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not torch.isfinite(loss):
                        raise ValueError("EWC loss must be a finite scalar tensor")
                    if not loss.requires_grad:
                        raise ValueError("EWC loss must be differentiable")
                    gradients = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
                    n_seen += 1
                    for (name, parameter), gradient in zip(params.items(), gradients):
                        square = torch.zeros_like(parameter) if gradient is None else gradient.detach().square()
                        if not torch.isfinite(square).all():
                            raise ValueError("EWC squared gradients must be finite")
                        fisher[name] = fisher[name] * ((n_seen - 1) / n_seen) + square / n_seen
            if n_seen == 0:
                raise ValueError("EWC requires at least one batch")
        finally:
            for module, training in modes:
                module.training = training
        state = EWCState(anchor=anchor, fisher=fisher, batches_seen=n_seen)
        self._validate_state(state)
        self.state = state
        return self.state

    def penalty(self) -> torch.Tensor:
        """当前参数对锚点的 Fisher 加权偏离惩罚 (λ/2)·Σ F_i (θ_i−θ*_i)²。"""
        params = self._validate_state(self.state)
        reference = next(iter(params.values()), None)
        total = torch.zeros(()) if reference is None else reference.new_zeros(())
        if not self.state.anchor:
            return total
        for n, p in params.items():
            if not torch.isfinite(p).all():
                raise ValueError("EWC model parameters must be finite")
            f = self.state.fisher[n].to(p.device)
            a = self.state.anchor[n].to(p.device)
            total = total + (f * (p - a) ** 2).sum()
        result = 0.5 * self.lambda_ewc * total
        if not torch.isfinite(result):
            raise ValueError("EWC penalty must be finite")
        return result
