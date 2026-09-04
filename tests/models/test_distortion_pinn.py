# tests/models/test_distortion_pinn.py
"""畸变场空间守恒约束（Phase 3 PINN）单元测试。

覆盖：面积权重几何量、合成偏差场/干净场契约，以及质量守恒（面积加权净偏差为零）
与动量守恒（图拉普拉斯平滑）两个残差的物理性质——常场/光滑场残差≈0、粗糙场残差大、
梯度可回传。
"""

import torch

from dsnnml.models.gnn_topology import build_annulus_graph
from dsnnml.models.pinn_framework import (
    DistortionMassConservationConstraint,
    DistortionMomentumSmoothnessConstraint,
)
from dsnnml.training.distortion_data import (
    area_weights,
    synth_cond_field,
)

N_RINGS, N_SECTORS = 6, 16
N_NODES = N_RINGS * N_SECTORS


# ── 几何量 / 合成数据契约 ──────────────────────────────────────────
class TestGeometryAndData:
    def test_area_weights_normalized(self):
        a = area_weights(N_RINGS, N_SECTORS)
        assert a.shape == (N_NODES,)
        assert torch.isclose(a.sum(), torch.tensor(1.0), atol=1e-6)
        assert (a > 0).all()

    def test_area_weights_outer_rings_heavier(self):
        """同序节点：外圈半径大→面积权重大（按圈单调不减）。"""
        a = area_weights(N_RINGS, N_SECTORS).reshape(N_RINGS, N_SECTORS)
        ring_w = a[:, 0]                       # 每圈代表权重（同圈等权）
        assert torch.all(ring_w[1:] >= ring_w[:-1])

    def test_deviation_field_zero_area_mean(self):
        """deviation=True 时每个样本的面积加权均值≈0。"""
        a = area_weights(N_RINGS, N_SECTORS)
        _, fields = synth_cond_field(64, N_RINGS, N_SECTORS, deviation=True, seed=1)
        net = (fields * a.unsqueeze(0)).sum(dim=1)
        assert torch.allclose(net, torch.zeros_like(net), atol=1e-5)

    def test_raw_field_not_zero_area_mean(self):
        """默认（非 deviation）场不保证零面积均值——契约未被改动。"""
        a = area_weights(N_RINGS, N_SECTORS)
        _, fields = synth_cond_field(64, N_RINGS, N_SECTORS, deviation=False, seed=1)
        net = (fields * a.unsqueeze(0)).sum(dim=1)
        assert net.abs().mean() > 1e-3

    def test_return_clean_shapes_and_noise(self):
        conds, noisy, clean = synth_cond_field(
            32, N_RINGS, N_SECTORS, noise=0.05, seed=2, return_clean=True
        )
        assert conds.shape == (32, 4)
        assert noisy.shape == clean.shape == (32, N_NODES)
        # clean 无噪声、noisy 含噪声：二者有差且差量级≈噪声
        diff = (noisy - clean).std().item()
        assert 0.01 < diff < 0.2

    def test_default_call_unchanged(self):
        """默认签名（旧调用）仍返回二元组，行为不变。"""
        out = synth_cond_field(8, N_RINGS, N_SECTORS)
        assert isinstance(out, tuple) and len(out) == 2


# ── 质量守恒：面积加权净偏差为零 ───────────────────────────────────
class TestMassConservation:
    def test_zero_on_deviation_field(self):
        a = area_weights(N_RINGS, N_SECTORS)
        c = DistortionMassConservationConstraint(a)
        _, fields = synth_cond_field(64, N_RINGS, N_SECTORS, deviation=True, seed=3)
        r = c.residual(fields, None, None)
        assert r.item() < 1e-8

    def test_constant_field_residual_equals_square(self):
        """常场 φ=c：面积加权净偏差=c（Σa=1），残差=c²。"""
        a = area_weights(N_RINGS, N_SECTORS)
        c = DistortionMassConservationConstraint(a)
        field = torch.full((4, N_NODES), 0.7)
        r = c.residual(field, None, None)
        assert torch.isclose(r, torch.tensor(0.49), atol=1e-5)

    def test_name(self):
        a = area_weights(N_RINGS, N_SECTORS)
        assert DistortionMassConservationConstraint(a).name == "mass_conservation"


# ── 动量守恒：图拉普拉斯平滑 ───────────────────────────────────────
class TestMomentumSmoothness:
    def _constraint(self):
        g = build_annulus_graph(N_RINGS, N_SECTORS)
        a = area_weights(N_RINGS, N_SECTORS)
        return DistortionMomentumSmoothnessConstraint(g.adjacency, a)

    def test_zero_on_constant_field(self):
        """常场：Âφ=φ（行归一化，行和为1）→ (I−Â)φ=0 → 残差0。"""
        c = self._constraint()
        field = torch.full((4, N_NODES), 1.3)
        r = c.residual(field, None, None)
        assert r.item() < 1e-10

    def test_smooth_lower_than_rough(self):
        """光滑（去噪）场残差 < 粗糙（含噪）场残差。"""
        c = self._constraint()
        _, noisy, clean = synth_cond_field(
            48, N_RINGS, N_SECTORS, noise=0.08, seed=4, return_clean=True
        )
        assert c.residual(clean, None, None).item() < c.residual(noisy, None, None).item()

    def test_gradient_flows(self):
        """残差对场可微（能驱动训练）。"""
        c = self._constraint()
        field = torch.randn(4, N_NODES, requires_grad=True)
        r = c.residual(field, None, None)
        r.backward()
        assert field.grad is not None and torch.isfinite(field.grad).all()

    def test_name(self):
        assert self._constraint().name == "momentum_conservation"
