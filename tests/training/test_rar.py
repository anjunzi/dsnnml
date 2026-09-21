# tests/training/test_rar.py
"""RAR 残差自适应配点采样器单测（方案 5.3.5）。

合成一个"已知高残差区"的残差函数，验证加密确实把配点拉向高残差区，
并核对预热/周期/封顶/配置桥接等契约。
"""

import torch

from dsnnml.training.config import RARConfig
from dsnnml.training.rar import RARSampler


def _sampler(**kw):
    kw.setdefault("n_initial", 50)
    kw.setdefault("top_k", 50)
    kw.setdefault("n_max", 400)
    kw.setdefault("pool_size", 500)
    kw.setdefault("warmup_steps", 100)
    kw.setdefault("refine_every", 50)
    return RARSampler(bounds=([0.0], [1.0]), **kw)


def _hotspot_residual(points):
    # 残差集中在 x≈0.8 附近（高斯峰），模拟激波/边界层高梯度区
    x = points[:, 0]
    return torch.exp(-((x - 0.8) ** 2) / (2 * 0.02**2))


class TestSamplingBasics:
    def test_initial_points_in_bounds(self):
        s = _sampler()
        p = s.initial_points()
        assert p.shape == (50, 1)
        assert torch.all(p >= 0.0) and torch.all(p <= 1.0)

    def test_candidate_pool_size_and_bounds(self):
        s = _sampler(pool_size=300)
        pool = s.candidate_pool()
        assert pool.shape == (300, 1)
        assert torch.all((pool >= 0.0) & (pool <= 1.0))

    def test_multidim_bounds(self):
        s = RARSampler(
            bounds=([0.0, -1.0, 2.0], [1.0, 1.0, 5.0]),
            n_initial=20,
            top_k=10,
            n_max=100,
            pool_size=100,
        )
        p = s.initial_points()
        assert p.shape == (20, 3)
        assert torch.all(p[:, 1] >= -1.0) and torch.all(p[:, 2] <= 5.0)


class TestRefinement:
    def test_refine_grows_by_top_k(self):
        s = _sampler(top_k=30)
        pts = s.initial_points()
        n0 = pts.shape[0]
        pts2 = s.refine(pts, _hotspot_residual)
        assert pts2.shape[0] == n0 + 30

    def test_added_points_concentrate_in_hotspot(self):
        # 加密点应明显聚集在 x≈0.8（高残差区）
        s = _sampler(top_k=80, pool_size=2000)
        pts = s.initial_points()
        added = s.refine(pts, _hotspot_residual)[pts.shape[0] :]
        frac_near = (added[:, 0].sub(0.8).abs() < 0.1).float().mean().item()
        assert frac_near > 0.8, frac_near

    def test_refine_respects_n_max(self):
        s = _sampler(n_initial=50, top_k=100, n_max=120)
        pts = s.initial_points()
        pts = s.refine(pts, _hotspot_residual)  # 50→120（封顶，仅加 70）
        assert pts.shape[0] == 120
        pts = s.refine(pts, _hotspot_residual)  # 已满 → 不再增长
        assert pts.shape[0] == 120

    def test_refine_pool_smaller_than_topk(self):
        # 候选池比 top_k 小时只取池大小，不报错
        s = _sampler(top_k=200, pool_size=40, n_max=1000)
        pts = s.initial_points()
        out = s.refine(pts, _hotspot_residual)
        assert out.shape[0] == pts.shape[0] + 40


class TestSchedule:
    def test_no_refine_during_warmup(self):
        s = _sampler(warmup_steps=100, refine_every=50)
        assert not s.should_refine(0)
        assert not s.should_refine(99)

    def test_refine_on_cadence_after_warmup(self):
        s = _sampler(warmup_steps=100, refine_every=50)
        assert s.should_refine(100)
        assert not s.should_refine(120)
        assert s.should_refine(150)
        assert s.should_refine(200)


class TestConfigBridge:
    def test_from_config_maps_fields(self):
        rar = RARConfig(warmup_steps=300, refine_every=70, top_k=25)
        s = RARSampler.from_config(
            rar, bounds=([0.0], [1.0]), n_initial=10, n_max=200, pool_size=100
        )
        assert s.warmup_steps == 300
        assert s.refine_every == 70
        assert s.top_k == 25


class TestValidation:
    def test_bad_bounds_raises(self):
        import pytest

        with pytest.raises(ValueError):
            RARSampler(bounds=([1.0], [0.0]))  # upper < lower

    def test_n_max_below_initial_raises(self):
        import pytest

        with pytest.raises(ValueError):
            RARSampler(bounds=([0.0], [1.0]), n_initial=100, n_max=50)
