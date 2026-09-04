# dsnnml/training/online/ewc.py
"""EWC（弹性权重巩固）—— 增量学习防灾难性遗忘（方案 6.5.4）。

黑匣模型长期运行随工况漂移微调时，朴素梯度下降会冲掉旧任务知识（灾难性遗忘）。EWC 在旧
任务上估计参数重要性（对角 Fisher 信息 `F_i = E[(∂L/∂θ_i)²]`），新数据训练时对损失加惩罚：
    L_total = L_new + (λ/2)·Σ_i F_i (θ_i − θ*_i)²
θ* 为旧任务收敛点（锚点）。重要参数（F 大）被强约束在锚点附近，次要参数自由适应新数据。

Ref: Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks", PNAS 2017.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class EWCState:
    """旧任务锚点：参数快照 θ* 与对角 Fisher F（按参数名索引）。"""
    anchor: dict[str, torch.Tensor] = field(default_factory=dict)
    fisher: dict[str, torch.Tensor] = field(default_factory=dict)


class EWC:
    """弹性权重巩固。先 `consolidate` 在旧任务数据上估 Fisher + 存锚点，
    新任务训练每步把 `penalty()` 加到损失。

    lambda_ewc：惩罚强度 λ（越大越「记得牢」）。
    """

    def __init__(self, model: nn.Module, lambda_ewc: float = 1.0):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.state = EWCState()

    @torch.no_grad()
    def _snapshot_params(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().clone() for n, p in self.model.named_parameters() if p.requires_grad}

    def consolidate(
        self,
        batches,
        loss_fn,
        *,
        max_batches: int | None = None,
    ) -> EWCState:
        """在旧任务数据上估对角 Fisher 并存锚点。

        batches: 可迭代，产出 (x, y)；loss_fn: (model, x, y) → 标量损失。
        Fisher_i = 平均 (∂L/∂θ_i)²。
        """
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        n_seen = 0
        self.model.eval()
        for i, (x, y) in enumerate(batches):
            if max_batches is not None and i >= max_batches:
                break
            self.model.zero_grad()
            loss = loss_fn(self.model, x, y)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.detach() ** 2
            n_seen += 1
        if n_seen > 0:
            for n in fisher:
                fisher[n] /= n_seen
        self.model.zero_grad()
        self.state = EWCState(anchor=self._snapshot_params(), fisher=fisher)
        return self.state

    def penalty(self) -> torch.Tensor:
        """当前参数对锚点的 Fisher 加权偏离惩罚 (λ/2)·Σ F_i (θ_i−θ*_i)²。"""
        if not self.state.anchor:
            return torch.zeros((), device=next(self.model.parameters()).device)
        total = torch.zeros((), device=next(self.model.parameters()).device)
        for n, p in self.model.named_parameters():
            if n in self.state.anchor:
                f = self.state.fisher[n].to(p.device)
                a = self.state.anchor[n].to(p.device)
                total = total + (f * (p - a) ** 2).sum()
        return 0.5 * self.lambda_ewc * total
