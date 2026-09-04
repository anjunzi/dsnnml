# dsnnml/models/drl/__init__.py
"""深度强化学习机制族（方案 5.3.2.5 DRL/SAC）。

SAC（Soft Actor-Critic）用于黑匣寻优 / 故障预测 / 模型修正（表5-5 三类奖励）。组件：
  · SquashedGaussianActor / QCritic —— 策略网络（重参数化 + tanh 压缩）/ Q 值网络
  · SACAgent —— Actor + 双 Critic + 温度自调（自动熵）+ 软更新目标网络
  · ReplayBuffer / PrioritizedReplayBuffer —— 经验回放（均匀 / 优先 PER）
"""

from .replay import PrioritizedReplayBuffer, ReplayBuffer
from .sac import QCritic, SACAgent, SACConfig, SquashedGaussianActor

__all__ = [
    "SACAgent", "SACConfig", "SquashedGaussianActor", "QCritic",
    "ReplayBuffer", "PrioritizedReplayBuffer",
]
