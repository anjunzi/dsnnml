# tests/analysis/test_coverage.py
"""样本覆盖性分析单测（功能拆分 6.3：网格占据/边界覆盖/空窗报告）。"""

import pytest
import torch

from dsnnml.analysis import CoverageReport, analyze_coverage


class TestCoverage:
    def test_full_coverage_uniform(self):
        # 均匀铺满包线 → 各项覆盖率≈1
        g = torch.Generator().manual_seed(0)
        X = torch.rand(5000, 3, generator=g)
        rep = analyze_coverage(X, [(0, 1)] * 3, n_bins=10)
        assert isinstance(rep, CoverageReport)
        assert rep.marginal_coverage > 0.99
        assert rep.pairwise_coverage > 0.95
        assert rep.boundary_coverage == 1.0
        assert all(not d.empty_bins for d in rep.dims)

    def test_gap_detected(self):
        # 样本只占 [0,0.5) → 边缘占据≈50%，上半区全是空窗，上边界未覆盖
        g = torch.Generator().manual_seed(1)
        X = torch.rand(2000, 2, generator=g) * 0.5
        rep = analyze_coverage(X, [(0, 1)] * 2, n_bins=10)
        assert rep.marginal_coverage == pytest.approx(0.5, abs=0.11)
        for d in rep.dims:
            assert not d.upper_boundary_covered
            assert d.lower_boundary_covered
            assert len(d.empty_bins) >= 4
            # 空窗都在上半区
            assert all(a >= 0.45 for a, _ in d.empty_bins)
        assert rep.boundary_coverage == 0.5   # 4 个边界中只有 2 个下边界有样本

    def test_pairwise_catches_joint_gap(self):
        # 两维各自铺满、但联合只在对角带 → 边缘≈1 而两两投影明显<1（联合空窗被抓到）
        g = torch.Generator().manual_seed(2)
        t = torch.rand(3000, 1, generator=g)
        X = torch.cat([t, (t + 0.05 * torch.randn(3000, 1, generator=g)).clamp(0, 1)], dim=1)
        rep = analyze_coverage(X, [(0, 1)] * 2, n_bins=10)
        assert rep.marginal_coverage > 0.99
        assert rep.pairwise_coverage < 0.5

    def test_dim_names_and_format(self):
        X = torch.rand(100, 2)
        rep = analyze_coverage(X, [(0, 1)] * 2, dim_names=["N1", "T_inlet"])
        s = rep.format()
        assert "样本覆盖性" in s and "N1" in s and "T_inlet" in s

    def test_bad_shapes_raise(self):
        with pytest.raises(ValueError, match="二维"):
            analyze_coverage(torch.rand(10), [(0, 1)])
        with pytest.raises(ValueError, match="bounds"):
            analyze_coverage(torch.rand(10, 2), [(0, 1)] * 3)
