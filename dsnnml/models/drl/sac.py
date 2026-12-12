# dsnnml/models/drl/sac.py
"""SAC（Soft Actor-Critic）—— 黑匣寻优 / 故障预测 / 模型修正（方案 5.3.2.5 表5-6）。

最大熵强化学习：策略在最大化回报的同时最大化熵（鼓励探索）。组件按方案：
  · Actor π_θ(a|s)：均值+标准差，重参数化采样 + tanh 压缩到动作界（可微采样）；
  · 双 Critic Q_φ1,Q_φ2：缓解 Q 值过估计（取 min）；
  · 温度 α：自动调节熵正则权重（对目标熵 −dim(A) 做梯度），平衡探索与利用；
  · 软更新目标网络：φ′←τφ+(1−τ)φ′。

目标：J_Q 用 r+γ(1−done)(min Q′ − α·logπ′)；J_π=E[α·logπ − min Q]。SISO/MIMO 连续动作。
经验回放见 `replay.py`（均匀/PER）。属离线训练工具（依赖黑匣/降阶模型作环境）。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SACConfig:
    state_dim: int
    action_dim: int
    hidden: _typing.Union[int, None] = 256
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    target_entropy: _typing.Union[float, None] = None      # 默认 −action_dim
    action_low: float = -1.0
    action_high: float = 1.0
    device: str = "cpu"
    component_definition: _typing.Union[dict, None] = None


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


def _designed_body(in_dim, widths):
    if (not isinstance(widths, list) or not 1 <= len(widths) <= 4
            or any(type(v) is not int or not 1 <= v <= 256 for v in widths)):
        raise ValueError("invalid SAC hidden widths")
    layers = []
    for width in widths:
        layers.extend((nn.Linear(in_dim, width), nn.ReLU()))
        in_dim = width
    return layers


class SquashedGaussianActor(nn.Module):
    """策略网络：输出均值/对数标准差，重参数化采样 + tanh 压缩。"""

    LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0

    def __init__(self, state_dim, action_dim, hidden):
        super().__init__()
        if isinstance(hidden, list):
            self.body = nn.Sequential(*_designed_body(state_dim, hidden))
            hidden = hidden[-1]
        else:
            self.body = nn.Sequential(
                nn.Linear(state_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
        self.mean = nn.Linear(hidden, action_dim)
        self.log_std = nn.Linear(hidden, action_dim)

    def forward(self, s):
        h = self.body(s)
        mean = self.mean(h)
        log_std = self.log_std(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(self, s):
        """返回 (action∈(−1,1), log_prob, 确定性动作 tanh(mean))。"""
        mean, log_std = self.forward(s)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x = normal.rsample()                              # 重参数化
        a = torch.tanh(x)
        # tanh 压缩的 log_prob 修正
        log_prob = normal.log_prob(x) - torch.log(1 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return a, log_prob, torch.tanh(mean)


class QCritic(nn.Module):
    """Q 值网络 Q(s,a)。"""

    def __init__(self, state_dim, action_dim, hidden):
        super().__init__()
        if isinstance(hidden, list):
            self.net = nn.Sequential(*_designed_body(state_dim + action_dim, hidden), nn.Linear(hidden[-1], 1))
        else:
            self.net = _mlp(state_dim + action_dim, hidden, 1)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class SACAgent:
    """SAC 智能体：Actor + 双 Critic + 自动温度 + 软更新。"""

    def __init__(self, config: SACConfig):
        actor_hidden = critic_hidden = config.hidden
        if config.component_definition is not None:
            from dsnnml.domain.sac_architecture import sac_architecture_plan

            plan = sac_architecture_plan(config.component_definition, state_dim=config.state_dim, action_dim=config.action_dim)
            if (config.hidden is not None or config.device != "cpu" or config.action_low != -1.0
                    or config.action_high != 1.0 or config.target_entropy is not None):
                raise ValueError("custom SAC requires hidden=None, CPU and fixed action/entropy semantics")
            config = replace(config, component_definition=plan["definition"])
            actor_hidden = plan["definition"]["architecture"]["actor_hidden_dims"]
            critic_hidden = plan["definition"]["architecture"]["critic_hidden_dims"]
        self.config = config
        sd, ad = config.state_dim, config.action_dim
        self.actor = SquashedGaussianActor(sd, ad, actor_hidden).to(config.device)
        self.q1 = QCritic(sd, ad, critic_hidden).to(config.device)
        self.q2 = QCritic(sd, ad, critic_hidden).to(config.device)
        self.q1_t = QCritic(sd, ad, critic_hidden).to(config.device)
        self.q2_t = QCritic(sd, ad, critic_hidden).to(config.device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.target_entropy = config.target_entropy if config.target_entropy is not None else -float(ad)
        self.log_alpha = torch.zeros(1, device=config.device, requires_grad=True)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=config.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def _scale(self, a):
        lo, hi = self.config.action_low, self.config.action_high
        return lo + (a + 1.0) * 0.5 * (hi - lo)           # (−1,1) → [lo,hi]

    @torch.no_grad()
    def select_action(self, s, *, deterministic: bool = False):
        s = torch.as_tensor(s, dtype=torch.float32, device=self.config.device).reshape(1, -1)
        a, _, a_det = self.actor.sample(s)
        out = a_det if deterministic else a
        return self._scale(out).squeeze(0)

    def update(self, batch) -> dict:
        """一步梯度更新。batch=(s,a,r,s2,done)，动作为环境尺度（内部不再缩放 Q 的输入）。"""
        s, a, r, s2, done = (b.to(device=self.config.device, dtype=torch.float32) for b in batch)
        g, tau = self.config.gamma, self.config.tau

        # ── Critic ──
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(s2)
            a2 = self._scale(a2)
            q_t = torch.min(self.q1_t(s2, a2), self.q2_t(s2, a2)) - self.alpha * logp2
            target = r + g * (1 - done) * q_t
        q1_loss = F.mse_loss(self.q1(s, a), target)
        q2_loss = F.mse_loss(self.q2(s, a), target)
        self.q_opt.zero_grad()
        (q1_loss + q2_loss).backward()
        self.q_opt.step()

        # ── Actor ──
        a_new, logp, _ = self.actor.sample(s)
        a_new = self._scale(a_new)
        q_new = torch.min(self.q1(s, a_new), self.q2(s, a_new))
        actor_loss = (self.alpha.detach() * logp - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ── 温度 α ──
        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # ── 软更新目标网络 ──
        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_t.parameters()):
                pt.mul_(1 - tau).add_(tau * p)
            for p, pt in zip(self.q2.parameters(), self.q2_t.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

        return {
            "q_loss": float((q1_loss + q2_loss).item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
        }
