# tests/coupling/test_conservation_filter.py
"""界面物理约束滤波单测（方案 6.3.1.1 表6-12）。

验证：质量比例修正后面积加权总流量=目标、能量加权拉平后质量加权均焓=目标、
残差重分配后总和=目标、单调性截断、Ma 校验触发、阈值门控、IF-01 全流程。
"""

import pytest
import torch

from dsnnml.coupling import ConservationFilter, ConservationFilterConfig


def _area(n=12):
    # 模拟环带面积权重（∝ 半径，非均匀）
    return torch.linspace(1.0, 2.0, n)


class TestMassConservation:
    def test_proportional_correction_meets_target(self):
        f = ConservationFilter(_area(12))
        flux = torch.rand(4, 12) + 0.5
        target = torch.full((4,), 1.3)
        corr, r_before, fired = f.mass_proportional(flux, target)
        a = f.area
        total_after = (corr * a).sum(-1)
        assert fired
        assert torch.allclose(total_after, target, atol=1e-5)

    def test_no_correction_below_tol(self):
        f = ConservationFilter(_area(12), ConservationFilterConfig(mass_tol=1e-3))
        flux = torch.ones(1, 12)
        target = (flux * f.area).sum(-1)            # 已守恒
        corr, r_before, fired = f.mass_proportional(flux, target)
        assert not fired
        assert torch.equal(corr, flux)
        assert r_before.max().item() < 1e-3


class TestEnergyConservation:
    def test_weighted_average_pulls_mean_to_target(self):
        f = ConservationFilter(_area(10))
        # Two rows exceed tolerance; the third must remain bit-for-bit unchanged.
        enth = torch.tensor([300.0, 400.0, 350.1]).unsqueeze(-1).repeat(1, 10)
        mass = torch.ones(3, 10)
        target = torch.full((3,), 350.0)
        corr, r_before, fired = f.energy_weighted(enth, mass, target)
        w = f.area * mass
        mean_after = (w * corr).sum(-1) / w.sum(-1)
        assert fired
        assert torch.allclose(mean_after[:2], target[:2], atol=1e-3)
        assert torch.equal(corr[2], enth[2])
        assert ((mean_after - target).abs() / target).max() <= f.config.energy_tol

    def test_energy_below_tol_untouched(self):
        f = ConservationFilter(_area(10), ConservationFilterConfig(energy_tol=5e-3))
        mass = torch.rand(1, 10) + 0.5
        w = f.area * mass
        # 构造均焓恰为 target 的场
        enth = torch.full((1, 10), 400.0)
        target = (w * enth).sum(-1) / w.sum(-1)
        corr, r_before, fired = f.energy_weighted(enth, mass, target)
        assert not fired
        assert torch.equal(corr, enth)


class TestResidualRedistribute:
    def test_redistribute_meets_total(self):
        f = ConservationFilter(_area(8))
        flux = torch.rand(2, 8)
        bleed = torch.rand(8) + 0.1
        target = torch.full((2,), 5.0)
        corr = f.residual_redistribute(flux, target, bleed)
        assert torch.allclose(corr.sum(-1), target, atol=1e-5)


class TestMonotonicity:
    def test_clamps_below_reference(self):
        f = ConservationFilter(_area(6))
        field = torch.tensor([[300.0, 280.0, 350.0, 270.0, 400.0, 310.0]])
        t_in = torch.full((1, 6), 290.0)
        clamped, n = f.enforce_monotonic(field, t_in)
        assert (clamped >= t_in).all()
        assert n == 2                                # 280,270 被截断

    def test_no_clip_when_all_above(self):
        f = ConservationFilter(_area(6))
        field = torch.full((1, 6), 400.0)
        t_in = torch.full((1, 6), 290.0)
        clamped, n = f.enforce_monotonic(field, t_in)
        assert n == 0
        assert torch.equal(clamped, field)


class TestThermoConsistency:
    def test_needs_recompute_on_large_mach_dev(self):
        f = ConservationFilter(_area(4), ConservationFilterConfig(mach_tol=0.02))
        assert f.needs_recompute(torch.tensor(0.65), torch.tensor(0.60))   # ~8% > 2%
        assert not f.needs_recompute(torch.tensor(0.601), torch.tensor(0.60))


class TestApplyIF01:
    def test_residual_measured_after_lower_bound(self):
        f = ConservationFilter(torch.ones(2))
        _, h, report = f.apply_if01(torch.ones(2), torch.full((2,), 300.),
                                    torch.tensor(1.), torch.tensor(300.), torch.full((2,), 400.))
        assert float(h.mean()) == 400
        assert report.energy_residual_after == pytest.approx(1 / 3)

    def test_zero_flow_cannot_be_proportionally_corrected(self):
        f = ConservationFilter(torch.ones(2))
        flux, _, changed = f.mass_proportional(torch.zeros(2), torch.tensor(1.))
        assert not changed
        assert torch.equal(flux, torch.zeros(2))

    def test_batch_only_changes_rows_over_tolerance(self):
        f = ConservationFilter(torch.ones(2))
        flux = torch.tensor([[1., 1.], [2., 2.]])
        result, _, changed = f.mass_proportional(flux, torch.tensor([1.0001, 1.]))
        assert changed
        assert torch.equal(result[0], flux[0])
        assert torch.allclose(result[1], torch.ones(2))

    def test_full_pipeline_restores_conservation(self):
        f = ConservationFilter(_area(16))
        flux = torch.rand(5, 16) + 0.5
        enth = torch.rand(5, 16) * 50 + 320
        tgt_m = torch.full((5,), 1.5)
        tgt_h = torch.full((5,), 340.0)
        t_in = torch.full((5, 16), 300.0)
        flux_c, enth_c, res = f.apply_if01(flux, enth, tgt_m, tgt_h, t_in)
        # 校正后残差应落到阈值内
        assert res.mass_residual_after < 1e-3
        assert res.energy_residual_after < 5e-3
        assert res.mass_corrected and res.energy_corrected
        assert (enth_c >= t_in).all()
        assert flux_c.shape == flux.shape
