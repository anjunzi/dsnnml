# tests/models/test_cnn_field.py
"""CNN 规则网格场编码器单测（方案 5.3.2.2）。

验证：特征向量/回归输出形状、空间场回归可学习（R²>0.9）、ONNX 友好、多通道。
"""
import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder


def _cfg(in_ch=1, channels=(8, 16, 16), n_out=1):
    return CNNFieldConfig(in_channels=in_ch, channels=list(channels), n_outputs=n_out)


def _field_energy(n, H=8, W=8, seed=0):
    # 网格场 → 目标 = 空间能量（畸变强度，平移不变 → 卷积+全局池可学）
    # 注：CNN+全局平均池天然平移不变，故目标须是平移不变统计量（能量/方差），
    # 不能是依赖绝对位置的量（如中心 vs 角点对比，那是卷积学不到的）。
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, 1, H, W, generator=g)
    amp = (0.5 + torch.rand(n, 1, 1, 1, generator=g) * 2.0)   # 每样本不同强度
    X = base * amp
    y = X.pow(2).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)   # 空间能量
    return X, y


class TestShapes:
    def test_regression_output(self):
        m = CNNFieldEncoder(_cfg(n_out=3))
        out = m(torch.randn(4, 1, 8, 8))
        assert out.shape == (4, 3)

    def test_feature_vector(self):
        m = CNNFieldEncoder(_cfg(channels=(16, 32, 64), n_out=0))
        feat = m.encode(torch.randn(4, 1, 8, 8))
        assert feat.shape == (4, 64)
        # n_out=0 → forward 返回特征
        assert m(torch.randn(2, 1, 8, 8)).shape == (2, 64)

    def test_multichannel_input(self):
        m = CNNFieldEncoder(_cfg(in_ch=4))
        out = m(torch.randn(3, 4, 8, 8))
        assert out.shape == (3, 1)

    def test_variable_grid_size(self):
        # 自适应池化 → 任意 H×W 都出固定特征
        m = CNNFieldEncoder(_cfg(channels=(8, 16, 32), n_out=0))
        assert m.encode(torch.randn(2, 1, 16, 12)).shape == (2, 32)


class TestLearnability:
    def test_spatial_regression_learns(self):
        torch.manual_seed(0)
        m = CNNFieldEncoder(_cfg(channels=(16, 32, 32), n_out=1))
        X, y = _field_energy(256)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        m.train()
        for _ in range(250):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(m(X), y)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            Xt, yt = _field_energy(80, seed=99)
            pred = m(Xt)
            ss_res = (pred - yt).pow(2).sum()
            ss_tot = (yt - yt.mean()).pow(2).sum()
            r2 = 1 - (ss_res / ss_tot).item()
        assert r2 > 0.9, r2


class TestONNXFriendly:
    def test_matches_onnx(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import onnx  # noqa: F401
        m = CNNFieldEncoder(_cfg(channels=(8, 16, 16), n_out=2)).eval()
        path = tmp_path / "cnn.onnx"
        torchscript_export(m, (torch.randn(1, 1, 8, 8),), str(path),
                          input_names=["field"], output_names=["out"],
                          dynamic_axes={"field": {0: "b"}, "out": {0: "b"}},
                          opset_version=18, dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        x = torch.randn(3, 1, 8, 8)
        got = sess.run(None, {"field": x.numpy()})[0]
        with torch.no_grad():
            ref = m(x).numpy()
        assert np.abs(got - ref).max() < 1e-4
