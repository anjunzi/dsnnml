# tests/models/test_dmd_reducer.py
"""DMD 动态模态分解单测（方案 6.3.3.4，验收：频率误差≤5%、重构 MAPE≤3%）。

合成已知频率的非定常场，验证 DMD 五步推导能恢复频率/增长率、低误差重构、外推预测。
"""

import math

import pytest
import torch

from dsnnml.models.reduction import DMDReducer


def _two_freq_field(D=40, N=200, f1=1.0, f2=3.0, dt=0.02, decay=0.0):
    """两列**行波**叠加（DMD 友好，每频空间秩 2）：

        u(x,t) = e^{−d t}·sin(πx + 2πf₁t) + 0.5·sin(2πx + 2πf₂t)

    行波在 {sin,cos} 空间平面内旋转，对应一对共轭特征值 e^{±i2πf dt}，
    两频共 4 个 DMD 特征值 {±f₁,±f₂}（不像驻波那样空间秩亏导致伪模态）。返回 (N, D)。
    """
    x = torch.linspace(0, 1, D)
    t = (torch.arange(N) * dt).unsqueeze(1)
    env = torch.exp(-decay * t)
    w1 = env * torch.sin(math.pi * x.unsqueeze(0) + 2 * math.pi * f1 * t)
    w2 = 0.5 * torch.sin(2 * math.pi * x.unsqueeze(0) + 2 * math.pi * f2 * t)
    return w1 + w2, dt


class TestFitAndFrequencies:
    def test_recovers_known_frequencies(self):
        snaps, dt = _two_freq_field(f1=1.0, f2=3.0, dt=0.02, N=200)
        model, rep = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        # 取正频率，匹配到 {1,3} Hz，误差≤5%
        freqs = sorted(abs(f) for f in rep.frequencies)
        pos = sorted(set(round(f, 2) for f in freqs if f > 0.1))
        # 应出现 ~1Hz 与 ~3Hz
        assert any(abs(f - 1.0) / 1.0 < 0.05 for f in pos), pos
        assert any(abs(f - 3.0) / 3.0 < 0.05 for f in pos), pos

    def test_reconstruction_mape_small(self):
        snaps, dt = _two_freq_field(N=200)
        _, rep = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        assert rep.reconstruction_mape < 3.0, rep.reconstruction_mape

    def test_growth_rate_near_zero_for_undamped(self):
        # 无衰减振荡 → 增长率 Re(ω)≈0
        snaps, dt = _two_freq_field(decay=0.0, N=200)
        model, _ = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        assert model.growth_rates().abs().max().item() < 0.2

    def test_detects_decay(self):
        # 带衰减 → 至少一个模态增长率显著为负
        snaps, dt = _two_freq_field(decay=1.5, N=200)
        model, _ = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        assert model.growth_rates().min().item() < -0.5


class TestPredict:
    def test_predict_shape_and_real(self):
        snaps, dt = _two_freq_field(D=30, N=150)
        model, _ = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        out = model.predict(50)
        assert out.shape == (50, 30)
        assert out.dtype == torch.float32

    def test_reconstruct_matches_training(self):
        snaps, dt = _two_freq_field(N=150)
        model, _ = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        recon = model.reconstruct(snaps.shape[0])
        rel = (recon - snaps).norm() / snaps.norm()
        assert rel.item() < 0.05

    def test_extrapolation_stays_bounded(self):
        # 等幅振荡外推不应爆炸
        snaps, dt = _two_freq_field(decay=0.0, N=200)
        model, _ = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        future = model.predict(400)
        assert torch.isfinite(future).all()
        assert future.abs().max().item() < 5 * snaps.abs().max().item()


class TestModeSelection:
    def test_energy_threshold_selects_rank(self):
        snaps, dt = _two_freq_field(N=200)
        _, rep = DMDReducer.fit(snaps, energy_threshold=0.999, dt=dt)
        # 两个驻波（各两个共轭模态）→ 秩应在 4 附近
        assert 2 <= rep.n_modes <= 8

    def test_explicit_n_modes(self):
        snaps, dt = _two_freq_field(N=200)
        model, rep = DMDReducer.fit(snaps, n_modes=4, dt=dt)
        assert rep.n_modes == 4
        assert model.modes.shape == (40, 4)


class TestValidation:
    def test_too_few_snapshots_raises(self):
        with pytest.raises(ValueError, match="至少需要"):
            DMDReducer.fit(torch.randn(2, 10))

    def test_non_2d_raises(self):
        with pytest.raises(ValueError, match="二维"):
            DMDReducer.fit(torch.randn(10))

    def test_bad_n_modes_raises(self):
        with pytest.raises(ValueError, match="越界"):
            DMDReducer.fit(torch.randn(20, 10), n_modes=999)
