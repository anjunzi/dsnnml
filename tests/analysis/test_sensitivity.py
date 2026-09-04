# tests/analysis/test_sensitivity.py
"""全局敏感性分析单测（方案 6.6）。

用 Ishigami 标准基准（解析 Sobol 指数已知）+ 加性线性函数验证 Sobol/Morris 正确性。
"""

import math

import pytest
import torch

from dsnnml.analysis import MorrisResult, SobolResult, morris_screening, sobol_indices


def _ishigami(X, a=7.0, b=0.1):
    # f = sin(x1) + a·sin²(x2) + b·x3⁴·sin(x1)，x∈U[-π,π]
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    return torch.sin(x1) + a * torch.sin(x2) ** 2 + b * x3**4 * torch.sin(x1)


_PI_BOUNDS = [(-math.pi, math.pi)] * 3


class TestSobolIshigami:
    def test_known_first_order(self):
        # 解析：S1≈0.314, S2≈0.442, S3≈0
        res = sobol_indices(_ishigami, _PI_BOUNDS, n_samples=8192, seed=0)
        assert isinstance(res, SobolResult)
        s1, s2, s3 = res.first_order
        assert 0.24 < s1 < 0.40, s1
        assert 0.36 < s2 < 0.52, s2
        assert s3 < 0.06, s3

    def test_x3_interaction_only(self):
        # x3 一阶≈0 但全阶显著（仅通过与 x1 的交互）→ ST3 − S3 > 0.1
        res = sobol_indices(_ishigami, _PI_BOUNDS, n_samples=8192, seed=1)
        s3 = res.first_order[2]
        st3 = res.total_order[2]
        assert st3 > 0.12, st3
        assert (st3 - s3) > 0.10

    def test_ranking_by_total(self):
        # 全阶排序：x1(ST≈0.56) > x2(≈0.44) > x3(≈0.24)
        res = sobol_indices(_ishigami, _PI_BOUNDS, n_samples=8192, seed=2)
        assert res.ranking()[0] == 0          # x1 全阶最高
        assert res.ranking()[-1] == 2         # x3 最低

    def test_format_text(self):
        res = sobol_indices(_ishigami, _PI_BOUNDS, n_samples=1024)
        assert "Sobol" in res.format()


class TestSobolAdditive:
    def test_linear_weights(self):
        # f = 2x0 + 1x1 + 0x2，U[0,1] → S0:S1:S2 ≈ 4:1:0，一阶≈全阶（无交互）
        def f(X):
            return 2 * X[:, 0] + 1 * X[:, 1] + 0 * X[:, 2]
        res = sobol_indices(f, [(0.0, 1.0)] * 3, n_samples=8192, seed=3)
        s0, s1, s2 = res.first_order
        assert s0 == pytest.approx(0.8, abs=0.05)
        assert s1 == pytest.approx(0.2, abs=0.05)
        assert s2 < 0.02
        # 无交互 → 全阶≈一阶
        for i in range(3):
            assert abs(res.total_order[i] - res.first_order[i]) < 0.05

    def test_input_names_carried(self):
        def f(X):
            return X[:, 0] + X[:, 1]
        res = sobol_indices(f, [(0.0, 1.0)] * 2, n_samples=512,
                            input_names=["N1", "Wf"])
        assert res.input_names == ["N1", "Wf"]


class TestMorris:
    def test_ranks_influence(self):
        # f = 5x0 + 1x1 + 0x2 → μ* 排序 x0 > x1 > x2
        def f(X):
            return 5 * X[:, 0] + 1 * X[:, 1] + 0 * X[:, 2]
        res = morris_screening(f, [(0.0, 1.0)] * 3, n_trajectories=64, seed=0)
        assert isinstance(res, MorrisResult)
        assert res.ranking() == [0, 1, 2]
        assert res.mu_star[2] < 1e-6          # x2 无影响

    def test_mu_star_proportional_to_slope(self):
        def f(X):
            return 3 * X[:, 0] + 1 * X[:, 1]
        res = morris_screening(f, [(0.0, 1.0)] * 2, n_trajectories=80, seed=1)
        # 线性 → μ* ≈ |斜率|
        assert res.mu_star[0] == pytest.approx(3.0, abs=0.2)
        assert res.mu_star[1] == pytest.approx(1.0, abs=0.2)


class TestValidation:
    def test_bad_bounds_raises(self):
        with pytest.raises(ValueError, match="bounds"):
            sobol_indices(lambda X: X[:, 0], [1.0, 2.0, 3.0], n_samples=16)
