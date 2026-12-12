# tests/models/test_transition_layer.py
"""平滑过渡层 + 模态截断补偿单测（方案 6.5.3 / 6.5.1）。"""
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.transition_layer import (
    ModalTruncationCompensator,
    SmoothTransitionConfig,
    SmoothTransitionLayer,
)


class TestSmoothTransition:
    def _layer(self, smoothness="c1"):
        return SmoothTransitionLayer(SmoothTransitionConfig(t_start=1.0, t_end=2.0, smoothness=smoothness))

    def test_endpoints(self):
        L = self._layer()
        assert L.weight(torch.tensor(0.5)).item() == pytest.approx(1.0)   # 窗口前 → 全高维
        assert L.weight(torch.tensor(1.0)).item() == pytest.approx(1.0)
        assert L.weight(torch.tensor(2.0)).item() == pytest.approx(0.0)   # 窗口后 → 全低维
        assert L.weight(torch.tensor(3.0)).item() == pytest.approx(0.0)

    def test_midpoint_half(self):
        L = self._layer()
        assert L.weight(torch.tensor(1.5)).item() == pytest.approx(0.5, abs=1e-6)

    def test_monotonic_decreasing(self):
        L = self._layer()
        ts = torch.linspace(1.0, 2.0, 50)
        w = L.weight(ts)
        assert torch.all(w[1:] <= w[:-1] + 1e-7)

    def test_c1_zero_first_derivative_at_ends(self):
        # 端点一阶导≈0（无速度跳变 → 抑制振荡）
        L = self._layer("c1")
        eps = 1e-4
        d_start = (L.weight(torch.tensor(1.0 + eps)) - L.weight(torch.tensor(1.0))) / eps
        d_end = (L.weight(torch.tensor(2.0)) - L.weight(torch.tensor(2.0 - eps))) / eps
        assert abs(d_start.item()) < 1e-2
        assert abs(d_end.item()) < 1e-2

    def test_c2_zero_second_derivative_at_ends(self):
        # quintic 端点二阶导≈0（真正 C²）
        L = self._layer("c2")
        eps = 1e-3
        def second(t):
            return (L.weight(torch.tensor(t + eps)) - 2 * L.weight(torch.tensor(t))
                    + L.weight(torch.tensor(t - eps))) / eps**2
        assert abs(second(1.0 + 1e-3).item()) < 0.5
        assert abs(second(2.0 - 1e-3).item()) < 0.5

    def test_blend_suppresses_jump(self):
        # 高/低维输出差一大跳变；混合后跨窗口连续、无阶跃
        L = self._layer()
        y_high = torch.full((1, 4), 10.0)
        y_low = torch.full((1, 4), 0.0)
        ts = torch.linspace(0.5, 2.5, 100)
        outs = torch.stack([L.blend(t, y_high, y_low)[0, 0] for t in ts])
        jumps = (outs[1:] - outs[:-1]).abs().max()
        # 直接切换跳变=10；平滑过渡后单步跳变应 <<10（>90% 衰减）
        assert jumps.item() < 1.0

    def test_blend_broadcast_shape(self):
        L = self._layer()
        out = L.blend(torch.tensor(1.5), torch.randn(3, 5), torch.randn(3, 5))
        assert out.shape == (3, 5)

    def test_bad_window_raises(self):
        with pytest.raises(ValueError, match="t_end"):
            SmoothTransitionLayer(SmoothTransitionConfig(t_start=2.0, t_end=1.0))


class TestModalCompensator:
    def test_recovers_truncation_error(self):
        # 高阶系数是低阶的确定函数 → 补偿网络应恢复 >50% 截断误差
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        n_low, n_high = 6, 4
        W = torch.randn(n_low, n_high, generator=g)
        a_low = torch.randn(400, n_low, generator=g)
        a_high = torch.tanh(a_low @ W)               # 非线性确定关系

        comp = ModalTruncationCompensator(n_low, n_high, hidden=64)
        opt = torch.optim.Adam(comp.parameters(), lr=5e-3)
        baseline_err = a_high.pow(2).sum()           # 不补偿（â_high=0）的误差
        for _ in range(300):
            opt.zero_grad()
            pred = comp(a_low)
            loss = torch.nn.functional.mse_loss(pred, a_high)
            loss.backward()
            opt.step()
        with torch.no_grad():
            resid = (comp(a_low) - a_high).pow(2).sum()
        recovered = 1 - resid / baseline_err
        assert recovered.item() > 0.5, recovered.item()

    def test_forward_shape(self):
        comp = ModalTruncationCompensator(8, 3)
        out = comp(torch.randn(10, 8))
        assert out.shape == (10, 3)

    def test_onnx_friendly(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import numpy as np
        comp = ModalTruncationCompensator(6, 4).eval()
        path = tmp_path / "comp.onnx"
        torchscript_export(comp, (torch.randn(1, 6),), str(path),
                          input_names=["a_low"], output_names=["a_high"],
                          dynamic_axes={"a_low": {0: "b"}, "a_high": {0: "b"}},
                          opset_version=18, dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        x = torch.randn(3, 6)
        got = sess.run(None, {"a_low": x.numpy()})[0]
        with torch.no_grad():
            ref = comp(x).numpy()
        assert np.abs(got - ref).max() < 1e-5
