# tests/models/test_state_space_reduction.py
"""Krylov / 平衡截断状态空间降阶单测（方案 6.3.3.1/.5/.6）。

合成稳定 LTI 系统，验证：Krylov 矩匹配 + H2≤5%、BT Hankel 奇异值 + H∞ 误差界成立 +
降阶系统仍稳定、传递函数低频逼近、防御校验。
"""

import pytest
import torch

from dsnnml.models.reduction import (
    BalancedTruncationReducer,
    KrylovReducer,
    StateSpaceModel,
)


def _stable_siso(n=14, seed=0):
    """合成稳定 SISO LTI：A 对称负定（特征值实部<0），B/C 随机，D=0。"""
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(n, n, generator=g, dtype=torch.float64)
    A = -(M @ M.t()) - torch.eye(n, dtype=torch.float64)      # 对称负定 → 稳定
    B = torch.randn(n, 1, generator=g, dtype=torch.float64)
    C = torch.randn(1, n, generator=g, dtype=torch.float64)
    D = torch.zeros(1, 1, dtype=torch.float64)
    return StateSpaceModel(A, B, C, D)


class TestStateSpaceBase:
    def test_stable_detection(self):
        assert _stable_siso().is_stable()

    def test_transfer_function_shape(self):
        ssm = _stable_siso(n=10)
        s = torch.tensor([1j, 0.5j, 2j])
        G = ssm.transfer_function(s)
        assert G.shape == (3, 1, 1)
        assert torch.is_complex(G)

    def test_h2_norm_positive(self):
        assert _stable_siso().h2_norm() > 0


class TestKrylov:
    def test_reduces_order(self):
        ssm = _stable_siso(n=14)
        red, rep = KrylovReducer.reduce(ssm, order=6)
        assert red.config.n_states == 6
        assert rep.full_order == 14 and rep.reduced_order == 6

    def test_h2_error_within_5pct(self):
        ssm = _stable_siso(n=14, seed=1)
        red, rep = KrylovReducer.reduce(ssm, order=8)
        assert rep.h2_relative_error < 0.05, rep.h2_relative_error

    def test_low_frequency_moment_match(self):
        # σ=0 矩匹配 → 低频（s→0）传递函数应高度吻合
        ssm = _stable_siso(n=12, seed=2)
        red, _ = KrylovReducer.reduce(ssm, order=6)
        s = torch.tensor([0.0 + 1e-3j, 0.0 + 1e-2j])
        g_full = ssm.transfer_function(s)
        g_red = red.transfer_function(s)
        rel = (g_full - g_red).abs() / g_full.abs().clamp_min(1e-12)
        assert rel.max().item() < 1e-3

    def test_reduced_stable(self):
        ssm = _stable_siso(n=14, seed=3)
        red, _ = KrylovReducer.reduce(ssm, order=7)
        assert red.is_stable()

    def test_bad_order_raises(self):
        with pytest.raises(ValueError, match="越界"):
            KrylovReducer.reduce(_stable_siso(n=10), order=10)


class TestBalancedTruncation:
    def test_hankel_singular_values_decreasing(self):
        ssm = _stable_siso(n=12)
        _, rep = BalancedTruncationReducer.reduce(ssm, order=5)
        sv = rep.hankel_singular_values
        assert all(sv[i] >= sv[i + 1] - 1e-9 for i in range(len(sv) - 1))

    def test_hinf_error_bound_holds(self):
        # 频率网格上的 max|G−Ĝ|（H∞ 下界）应 ≤ 2Σσ_tail 上界
        ssm = _stable_siso(n=14, seed=4)
        red, rep = BalancedTruncationReducer.reduce(ssm, order=7)
        w = torch.logspace(-2, 2, 80)
        s = (1j * w).to(torch.cdouble)
        diff = (ssm.transfer_function(s) - red.transfer_function(s)).abs().max().item()
        assert diff <= rep.hinf_error_bound + 1e-9, (diff, rep.hinf_error_bound)

    def test_bt_h2_error_small(self):
        ssm = _stable_siso(n=14, seed=5)
        _, rep = BalancedTruncationReducer.reduce(ssm, order=9)
        assert rep.h2_relative_error < 0.05

    def test_reduced_stable(self):
        ssm = _stable_siso(n=12, seed=6)
        red, _ = BalancedTruncationReducer.reduce(ssm, order=6)
        assert red.is_stable()

    def test_unstable_input_raises(self):
        A = torch.eye(4, dtype=torch.float64)            # 正特征值 → 不稳定
        ssm = StateSpaceModel(A, torch.randn(4, 1, dtype=torch.float64),
                              torch.randn(1, 4, dtype=torch.float64),
                              torch.zeros(1, 1, dtype=torch.float64))
        with pytest.raises(ValueError, match="稳定"):
            BalancedTruncationReducer.reduce(ssm, order=2)


class TestCrossCheck:
    def test_bt_and_krylov_agree_at_high_order(self):
        # 高阶降阶时 BT 与 Krylov 都应接近全阶（H2 误差均小）→ 互为校核
        ssm = _stable_siso(n=14, seed=7)
        _, kr = KrylovReducer.reduce(ssm, order=10)
        _, bt = BalancedTruncationReducer.reduce(ssm, order=10)
        assert kr.h2_relative_error < 0.05
        assert bt.h2_relative_error < 0.05
