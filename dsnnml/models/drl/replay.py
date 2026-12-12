# dsnnml/models/drl/replay.py
"""经验回放池 —— 均匀回放 + 优先经验回放（PER，方案 5.3.2.5）。"""

from __future__ import annotations

import typing as _typing

import numpy as np
import torch


class ReplayBuffer:
    """均匀采样经验回放池（环形缓冲）。"""

    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.capacity = capacity
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((capacity, action_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, s2, done):
        i = self.ptr
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.done[i] = s2, done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: _typing.Union[np.random.Generator, None] = None):
        rng = rng or np.random.default_rng()
        idx = rng.integers(0, self.size, size=batch_size)
        return self._as_tensors(idx)

    def _as_tensors(self, idx):
        def t(x):
            return torch.from_numpy(x[idx])

        return t(self.s), t(self.a), t(self.r), t(self.s2), t(self.done)

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    """比例型优先经验回放（PER）：按 TD 误差优先级^α 采样，重要性权重 β 修正。"""

    def __init__(self, capacity, state_dim, action_dim, *, alpha: float = 0.6):
        super().__init__(capacity, state_dim, action_dim)
        self.alpha = alpha
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.max_priority = 1.0

    def add(self, s, a, r, s2, done):
        self.priorities[self.ptr] = self.max_priority      # 新样本给最高优先级
        super().add(s, a, r, s2, done)

    def sample(self, batch_size: int, *, beta: float = 0.4,
               rng: _typing.Union[np.random.Generator, None] = None):
        rng = rng or np.random.default_rng()
        prio = self.priorities[: self.size] ** self.alpha
        probs = prio / prio.sum()
        idx = rng.choice(self.size, size=batch_size, p=probs)
        weights = (self.size * probs[idx]) ** (-beta)
        weights = weights / weights.max()
        out = self._as_tensors(idx)
        return (*out, idx, torch.from_numpy(weights.astype(np.float32)))

    def update_priorities(self, indices, td_errors):
        p = np.abs(np.asarray(td_errors, dtype=np.float64)).flatten() + 1e-6
        self.priorities[indices] = p
        self.max_priority = max(self.max_priority, float(p.max()))
