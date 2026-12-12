# tests/models/test_pod_reducer.py
"""PODReducer 单元测试：拟合/正交性/能量选模/重建精度/ONNX 友好。"""
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.reduction import PODReducer


def _lowrank_field(n=400, d=60, k=4, noise=0.0, seed=0):
    """造一段秩约为 k 的合成场：field = mean + coeffs @ Bᵀ (+噪声)。"""
    g = torch.Generator().manual_seed(seed)
    # 真·正交基 (d, k)
    b_true, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
    # 递减幅度（保证奇异值有序、能量谱可分），列零均值（保证经验均值=真均值）
    amp = torch.linspace(5.0, 1.0, k)
    coeffs = torch.randn(n, k, generator=g) * amp
    coeffs = coeffs - coeffs.mean(dim=0)
    mean = torch.randn(d, generator=g) * 2
    field = mean + coeffs @ b_true.t()
    if noise:
        field = field + torch.randn(n, d, generator=g) * noise
    return field, b_true, mean


class TestFit:
    def test_buffers_shapes(self):
        field, _, _ = _lowrank_field(d=60, k=4)
        model, rep = PODReducer.fit(field, n_modes=4)
        assert model.field_mean.shape == (60,)
        assert model.basis.shape == (60, 4)
        assert model.explained_var.shape == (4,)
        assert rep.field_dim == 60 and rep.n_modes == 4 and rep.n_snapshots == 400

    def test_basis_orthonormal(self):
        field, _, _ = _lowrank_field(d=50, k=5)
        model, _ = PODReducer.fit(field, n_modes=5)
        gram = model.basis.t() @ model.basis
        assert torch.allclose(gram, torch.eye(5), atol=1e-5)

    def test_mean_recovered(self):
        field, _, mean = _lowrank_field(d=40, k=3)
        model, _ = PODReducer.fit(field, n_modes=3)
        assert torch.allclose(model.field_mean, mean, atol=1e-4)


class TestModeSelection:
    def test_energy_threshold_picks_true_rank(self):
        # 干净的秩-4 数据：99% 能量阈值应恰好选出 4 个模态
        field, _, _ = _lowrank_field(d=60, k=4, noise=0.0)
        model, rep = PODReducer.fit(field, energy_threshold=0.99)
        assert rep.n_modes == 4
        assert rep.energy_captured >= 0.99

    def test_fixed_n_modes_overrides_threshold(self):
        field, _, _ = _lowrank_field(d=60, k=4)
        model, rep = PODReducer.fit(field, n_modes=2, energy_threshold=0.999)
        assert rep.n_modes == 2

    def test_more_modes_more_energy(self):
        field, _, _ = _lowrank_field(d=60, k=6, noise=0.01)
        _, r2 = PODReducer.fit(field, n_modes=2)
        _, r5 = PODReducer.fit(field, n_modes=5)
        assert r5.energy_captured > r2.energy_captured
        assert r5.compress_ratio == pytest.approx(5 / 60)


class TestReconstruction:
    def test_lowrank_reconstructed_exactly(self):
        # 秩-4 无噪数据，保留 4 模态 → 近乎完美重建
        field, _, _ = _lowrank_field(d=60, k=4, noise=0.0)
        model, _ = PODReducer.fit(field, n_modes=4)
        assert model.reconstruction_error(field).item() < 1e-5

    def test_encode_decode_roundtrip(self):
        field, _, _ = _lowrank_field(d=50, k=4, noise=0.0)
        model, _ = PODReducer.fit(field, n_modes=4)
        coeff = model.encode(field)
        assert coeff.shape == (field.shape[0], 4)
        recon = model.decode(coeff)
        assert torch.allclose(recon, field, atol=1e-4)

    def test_error_decreases_with_modes(self):
        field, _, _ = _lowrank_field(d=80, k=8, noise=0.02)
        e2 = PODReducer.fit(field, n_modes=2)[0].reconstruction_error(field).item()
        e6 = PODReducer.fit(field, n_modes=6)[0].reconstruction_error(field).item()
        assert e6 < e2

    def test_batch_time_shape(self):
        field, _, _ = _lowrank_field(d=40, k=3)
        model, _ = PODReducer.fit(field, n_modes=3)
        x = torch.randn(8, 16, 40)         # (B, T, D)
        assert model.encode(x).shape == (8, 16, 3)
        assert model.forward(x).shape == (8, 16, 40)


class TestErrors:
    def test_non_2d_snapshots(self):
        with pytest.raises(ValueError, match="二维"):
            PODReducer.fit(torch.randn(10, 5, 3))

    def test_too_few_snapshots(self):
        with pytest.raises(ValueError, match="至少"):
            PODReducer.fit(torch.randn(1, 20))

    def test_n_modes_out_of_range(self):
        field, _, _ = _lowrank_field(d=30, k=3)
        with pytest.raises(ValueError, match="越界"):
            PODReducer.fit(field, n_modes=999)

    def test_bad_energy_threshold(self):
        field, _, _ = _lowrank_field(d=30, k=3)
        with pytest.raises(ValueError, match="energy_threshold"):
            PODReducer.fit(field, energy_threshold=1.5)


class TestONNXFriendly:
    def test_onnx_export_matches_torch(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        field, _, _ = _lowrank_field(d=50, k=4)
        model, _ = PODReducer.fit(field, n_modes=4)
        model.eval()

        x = torch.randn(3, 50)
        with torch.no_grad():
            y_torch = model(x)

        path = tmp_path / "pod.onnx"
        torchscript_export(
            model, (x,), str(path),
            input_names=["field"], output_names=["recon"],
            dynamic_axes={"field": {0: "batch"}, "recon": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(path)))

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"field": x.numpy()})[0]
        assert torch.allclose(y_torch, torch.from_numpy(y_onnx), atol=1e-5)
