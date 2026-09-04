# tests/coupling/test_time_alignment.py
"""多速率时间对齐单测（方案 6.3.1.3：Akima 插值 + 守恒三级处理）。

验证：Akima 精确插值光滑信号、不过冲、多通道、上/下采样、守恒积分保持、三级动作选择。
"""

import math

import pytest
import torch

from dsnnml.coupling import AkimaTimeAligner, AlignResult, TimeAlignConfig


class TestAkimaInterpolation:
    def test_interpolates_smooth_signal(self):
        al = AkimaTimeAligner()
        t_src = torch.linspace(0, 1, 21)            # 中频 1ms 等价
        y_src = torch.sin(2 * math.pi * t_src)
        t_dst = torch.linspace(0, 1, 101)           # 高频 0.1ms
        y_dst = al.align(t_src, y_src, t_dst)
        y_true = torch.sin(2 * math.pi * t_dst)
        assert (y_dst - y_true).abs().max() < 0.02

    def test_no_overshoot_on_kink(self):
        # 带拐点的单调数据：Akima 不过冲 → 插值值不超出相邻数据包络
        al = AkimaTimeAligner()
        t_src = torch.tensor([0., 1., 2., 3., 4., 5.])
        y_src = torch.tensor([0., 0., 0., 1., 1., 1.])     # 阶梯式单调
        t_dst = torch.linspace(0, 5, 200)
        y_dst = al.align(t_src, y_src, t_dst)
        assert y_dst.min() >= -1e-6 and y_dst.max() <= 1.0 + 1e-6

    def test_multichannel_shape(self):
        al = AkimaTimeAligner()
        t_src = torch.linspace(0, 1, 11)
        y_src = torch.randn(11, 4)
        t_dst = torch.linspace(0, 1, 31)
        out = al.align(t_src, y_src, t_dst)
        assert out.shape == (31, 4)

    def test_downsample_10x(self):
        # 0.1ms → 1ms 下采样
        al = AkimaTimeAligner()
        t_src = torch.linspace(0, 1, 101)
        y_src = torch.cos(3 * t_src)
        t_dst = torch.linspace(0, 1, 11)
        out = al.align(t_src, y_src, t_dst)
        assert out.shape == (11,)
        assert (out - torch.cos(3 * t_dst)).abs().max() < 0.01

    def test_passes_through_source_points(self):
        # 目标含源点时应复现源值（插值过点）
        al = AkimaTimeAligner()
        t_src = torch.linspace(0, 1, 11)
        y_src = torch.sin(5 * t_src)
        out = al.align(t_src, y_src, t_src)
        assert torch.allclose(out, y_src, atol=1e-5)

    def test_non_monotonic_src_raises(self):
        al = AkimaTimeAligner()
        with pytest.raises(ValueError, match="递增"):
            al.align(torch.tensor([0., 1., 0.5]), torch.randn(3), torch.linspace(0, 1, 5))


class TestConservation:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime not available")
    def test_conservative_cuda_preserves_device(self):
        times = torch.linspace(0, 1, 5, device="cuda")
        result = AkimaTimeAligner().align_conservative(times, torch.ones_like(times), times)
        assert result.values.device == times.device
        assert result.action == "direct"

    def test_different_windows_rejected(self):
        with pytest.raises(ValueError, match="endpoints"):
            AkimaTimeAligner().align_conservative(torch.linspace(0, 1, 5), torch.ones(5), torch.tensor([0., .5]))

    def test_direct_when_drift_tiny(self):
        # 高密源、目标也密 → 积分几乎不漂移 → direct
        al = AkimaTimeAligner()
        t_src = torch.linspace(0, 1, 201)
        y_src = torch.sin(2 * math.pi * t_src) + 2.0     # 正信号，积分非零
        t_dst = torch.linspace(0, 1, 401)
        res = al.align_conservative(t_src, y_src, t_dst)
        assert isinstance(res, AlignResult)
        assert res.action == "direct"
        assert res.cons_residual < 1e-3

    def test_scaled_corrects_integral(self):
        # 中等漂移 → scaled，校正后积分应≈源积分
        al = AkimaTimeAligner(TimeAlignConfig(tol_direct=1e-6, tol_scale=1.0))
        t_src = torch.linspace(0, 1, 9)
        y_src = torch.exp(t_src)
        t_dst = torch.linspace(0, 1, 7)
        res = al.align_conservative(t_src, y_src, t_dst)
        assert res.action == "scaled"
        q_src = torch.trapz(y_src, t_src)
        q_corr = torch.trapz(res.values, t_dst)
        assert torch.allclose(q_corr, q_src, rtol=1e-4)

    def test_recompute_flag_on_large_drift(self):
        # 极稀疏源 + 强曲率 → 积分漂移大 → recompute
        al = AkimaTimeAligner(TimeAlignConfig(tol_direct=1e-4, tol_scale=1e-4))
        t_src = torch.tensor([0., 0.5, 1.0])
        y_src = torch.tensor([0., 1.0, 0.0])
        t_dst = torch.linspace(0, 1, 50)
        res = al.align_conservative(t_src, y_src, t_dst)
        assert res.action == "recompute"
