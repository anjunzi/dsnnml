# tests/models/test_sac.py
"""SAC + 经验回放单测（方案 5.3.2.5）。

核心行为：在一步连续控制 bandit（最优动作=状态）上训练后，确定性策略奖励显著提升。
"""

import numpy as np
import pytest
import torch

from dsnnml.models.drl import (
    PrioritizedReplayBuffer,
    QCritic,
    ReplayBuffer,
    SACAgent,
    SACConfig,
    SquashedGaussianActor,
)


class TestActorCritic:
    def test_actor_sample(self):
        actor = SquashedGaussianActor(3, 2, 32)
        s = torch.randn(5, 3)
        a, logp, a_det = actor.sample(s)
        assert a.shape == (5, 2)
        assert logp.shape == (5, 1)
        assert torch.all(a.abs() <= 1.0)                  # tanh 压缩
        assert torch.isfinite(logp).all()

    def test_critic_shape(self):
        q = QCritic(3, 2, 32)
        assert q(torch.randn(4, 3), torch.randn(4, 2)).shape == (4, 1)

    def test_select_action_bounds(self):
        agent = SACAgent(SACConfig(state_dim=3, action_dim=2, hidden=32,
                                   action_low=-2.0, action_high=2.0))
        a = agent.select_action(np.zeros(3))
        assert a.shape == (2,)
        assert torch.all(a.abs() <= 2.0 + 1e-5)
        ad = agent.select_action(np.zeros(3), deterministic=True)
        assert ad.shape == (2,)


class TestReplay:
    def test_uniform_buffer(self):
        buf = ReplayBuffer(100, 3, 2)
        for _ in range(50):
            buf.add(np.random.randn(3), np.random.randn(2), 1.0, np.random.randn(3), 0.0)
        assert len(buf) == 50
        s, a, r, s2, d = buf.sample(16)
        assert s.shape == (16, 3) and a.shape == (16, 2) and r.shape == (16, 1)

    def test_per_prioritizes(self):
        buf = PrioritizedReplayBuffer(100, 2, 1, alpha=1.0)
        for _ in range(20):
            buf.add(np.random.randn(2), np.random.randn(1), 0.0, np.random.randn(2), 0.0)
        # 给索引 0 极高优先级 → 应被高频采样
        buf.update_priorities([0], [100.0])
        rng = np.random.default_rng(0)
        *_, idx, weights = buf.sample(200, beta=0.4, rng=rng)
        frac0 = float((idx == 0).mean())
        assert frac0 > 0.5, frac0
        assert weights.shape == (200,)
        assert torch.all(weights > 0)

    def test_per_update_priorities(self):
        buf = PrioritizedReplayBuffer(50, 2, 1)
        for _ in range(10):
            buf.add(np.zeros(2), np.zeros(1), 0.0, np.zeros(2), 0.0)
        buf.update_priorities([1, 2], [5.0, 3.0])
        assert buf.priorities[1] == pytest.approx(5.0 + 1e-6)


class TestSACLearning:
    def test_learns_bandit(self):
        # 一步 bandit：状态 s∈[-1,1]²，最优动作 a*=s，奖励 r=−mean((a−s)²)
        torch.manual_seed(0)
        np.random.seed(0)
        rng = np.random.default_rng(0)
        agent = SACAgent(SACConfig(state_dim=2, action_dim=2, hidden=64, lr=3e-3))
        buf = ReplayBuffer(20000, 2, 2)

        def reward(s, a):
            return -float(np.mean((a - s) ** 2))

        def eval_policy(n=200):
            tot = 0.0
            for _ in range(n):
                s = rng.uniform(-1, 1, size=2)
                a = agent.select_action(s, deterministic=True).numpy()
                tot += reward(s, a)
            return tot / n

        init_perf = eval_policy()
        # 采集 + 训练
        for step in range(2500):
            s = rng.uniform(-1, 1, size=2)
            a = agent.select_action(s).numpy()
            buf.add(s, a, reward(s, a), s, 1.0)           # done=1（一步）
            if len(buf) >= 256:
                agent.update(buf.sample(256, rng=rng))
        final_perf = eval_policy()

        # 学习后奖励显著提升，且接近最优（0）
        assert final_perf > init_perf + 0.1, (init_perf, final_perf)
        assert final_perf > -0.1, final_perf
