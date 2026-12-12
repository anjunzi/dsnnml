# tests/models/test_rbf_lifter.py
"""RBF 升维器单测（方案 6.3.1.2 高低维接口散点插值）。

合成已知光滑场，验证：粗源点→稠密目标网格的升维误差小、批时序、纯 matmul 等价于
torch、LOOCV 选 c、防御性校验。
"""
import math

import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.reduction import RBFLifter


def _grid(n, lo=0.0, hi=1.0):
    xs = torch.linspace(lo, hi, n)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)


def _smooth_field(coords):
    # 光滑测试场 f(x,y)=sin(πx)·cos(πy)
    x, y = coords[:, 0], coords[:, 1]
    return torch.sin(math.pi * x) * torch.cos(math.pi * y)


class TestFitAndLift:
    def test_lift_interpolates_smooth_field(self):
        src = _grid(8)                      # 64 源点
        tgt = _grid(21)                     # 441 目标点
        lifter, rep = RBFLifter.fit(src, tgt, c=0.3)
        f_src = _smooth_field(src).unsqueeze(0)      # (1, 64)
        f_tgt = lifter.lift(f_src)                   # (1, 441)
        f_true = _smooth_field(tgt).unsqueeze(0)
        rel = (f_tgt - f_true).norm() / f_true.norm()
        assert rel.item() < 0.02, rel.item()
        assert rep.source_dim == 64 and rep.target_dim == 441

    def test_lift_recovers_source_at_source_points(self):
        # 目标点取为源点本身 → 升维应近似恒等（插值过源点）
        src = _grid(6)
        lifter, _ = RBFLifter.fit(src, src, c=0.2)
        f = _smooth_field(src).unsqueeze(0)
        out = lifter.lift(f)
        assert torch.allclose(out, f, atol=1e-3)

    def test_batch_time_shapes(self):
        src, tgt = _grid(5), _grid(11)
        lifter, _ = RBFLifter.fit(src, tgt, c=0.3)
        f = torch.randn(4, 7, src.shape[0])          # (B,T,S)
        out = lifter.lift(f)
        assert out.shape == (4, 7, tgt.shape[0])

    def test_constant_field_preserved(self):
        # 常量场升维后仍≈常量（RBF 再现常数的基本一致性）
        src, tgt = _grid(7), _grid(15)
        lifter, _ = RBFLifter.fit(src, tgt, c=0.4)
        f = torch.full((1, src.shape[0]), 3.5)
        out = lifter.lift(f)
        assert torch.allclose(out, torch.full_like(out, 3.5), atol=0.05)


class TestShapeParameter:
    def test_loocv_selects_c_with_samples(self):
        src = _grid(7)
        tgt = _grid(13)
        # 多组光滑样本（不同相位）做 LOOCV
        phases = torch.linspace(0, 1.0, 8).unsqueeze(1)
        samples = torch.stack([
            torch.sin(math.pi * (src[:, 0] + p)) * torch.cos(math.pi * src[:, 1])
            for p in phases[:, 0]
        ])                                            # (8, S)
        lifter, rep = RBFLifter.fit(src, tgt, samples=samples)
        assert rep.c > 0
        assert math.isfinite(rep.loocv_error)

    def test_heuristic_c_without_samples(self):
        src, tgt = _grid(6), _grid(11)
        _, rep = RBFLifter.fit(src, tgt)
        assert rep.c > 0
        assert math.isnan(rep.loocv_error)   # 无样本 → loocv 记为 nan


class TestONNXFriendly:
    def test_matches_torch_under_onnx_export(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import onnx  # noqa: F401

        src, tgt = _grid(5), _grid(9)
        lifter, _ = RBFLifter.fit(src, tgt, c=0.3)
        lifter.eval()
        dummy = torch.randn(1, src.shape[0])
        path = tmp_path / "rbf.onnx"
        torchscript_export(
            lifter, (dummy,), str(path),
            input_names=["f_source"], output_names=["f_target"],
            dynamic_axes={"f_source": {0: "b"}, "f_target": {0: "b"}},
            opset_version=18, dynamo=False,
        )
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        x = torch.randn(3, src.shape[0])
        got = sess.run(None, {"f_source": x.numpy()})[0]
        with torch.no_grad():
            ref = lifter.lift(x).numpy()
        assert np.abs(got - ref).max() < 1e-5


class TestValidation:
    def test_lift_dim_mismatch_raises(self):
        src, tgt = _grid(4), _grid(7)
        lifter, _ = RBFLifter.fit(src, tgt, c=0.3)
        with pytest.raises(ValueError, match="source_dim"):
            lifter.lift(torch.randn(1, 99))

    def test_coord_dim_mismatch_raises(self):
        with pytest.raises(ValueError, match="坐标维"):
            RBFLifter.fit(torch.randn(5, 2), torch.randn(7, 3))

    def test_non_2d_coords_raises(self):
        with pytest.raises(ValueError, match="二维"):
            RBFLifter.fit(torch.randn(5), torch.randn(7, 2))
