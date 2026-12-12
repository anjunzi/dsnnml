# tests/models/test_field_surrogate.py
"""三维降维时序代理 FieldSurrogate 单测（方案 5.1 / 表6-1，POD+LSTM+RBF 组合）。

骨架验证：装配（fit POD/RBF + 搭 LSTM）、系数空间前馈、全链重建、FMU 逐步、ONNX 一致、
维度校验、系数空间可学习。精度达标待真实 CFD 数据。
"""
import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.field_surrogate import (
    FieldSurrogate,
    FieldSurrogateConfig,
    FieldSurrogateStepWrapper,
)


def _grid(n):
    xs = torch.linspace(0, 1, n)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)


def _snapshots(coarse_coords, n_snap=120, k=4, seed=0):
    # 低秩演化场：k 个空间模态各随机时序幅值 → 粗网格场快照 (N, D_coarse)
    g = torch.Generator().manual_seed(seed)
    D = coarse_coords.shape[0]
    basis, _ = torch.linalg.qr(torch.randn(D, k, generator=g))
    amp = torch.randn(n_snap, k, generator=g)
    return amp @ basis.t()


def _assemble(cond_dim=3, coarse=5, dense=11, n_modes=4):
    cc = _grid(coarse)                      # (coarse², 2)
    dc = _grid(dense)                       # (dense², 2)
    snaps = _snapshots(cc, n_snap=120)
    model, rep = FieldSurrogate.assemble(
        snaps, cc, dc, cond_dim=cond_dim, n_modes=n_modes,
        hidden_dims=[32, 32], seq_len=20,
    )
    return model, rep, cc, dc, snaps


class TestAssemble:
    def test_assembles_and_reports(self):
        model, rep, cc, dc, _ = _assemble()
        assert isinstance(model, FieldSurrogate)
        assert rep.pod_modes == 4
        assert rep.coarse_dim == cc.shape[0]
        assert rep.dense_dim == dc.shape[0]
        assert 0 < rep.pod_energy_captured <= 1.0

    def test_submodules_wired(self):
        model, _, cc, dc, _ = _assemble()
        assert model.lstm.config.input_dim == 3
        assert model.lstm.config.output_dim == 4          # 输出 r 系数
        assert model.pod.config.field_dim == cc.shape[0]
        assert model.rbf.config.source_dim == cc.shape[0]
        assert model.rbf.config.target_dim == dc.shape[0]


class TestForwardChain:
    def test_coeff_space_forward_shape(self):
        model, _, _, _, _ = _assemble()
        cond = torch.randn(2, 20, 3)
        coeff = model(cond)
        assert coeff.shape == (2, 20, 4)               # (B,T,r)

    def test_reconstruct_to_dense_face_matrix(self):
        model, _, cc, dc, _ = _assemble()
        cond = torch.randn(2, 20, 3)
        dense = model.reconstruct(cond)
        assert dense.shape == (2, 20, dc.shape[0])     # (B,T,D_dense)
        assert torch.isfinite(dense).all()

    def test_encode_field_gives_coeff_targets(self):
        model, _, cc, _, snaps = _assemble()
        coeff = model.encode_field(snaps)              # (N, r)
        assert coeff.shape == (snaps.shape[0], 4)


class TestFMUStep:
    def test_step_returns_dense_field(self):
        model, _, cc, dc, _ = _assemble()
        model.eval()
        state = model.init_inference_state(torch.device("cpu"))
        cond_t = torch.randn(1, 3)
        dense_t, state2 = model.step(cond_t, state)
        assert dense_t.shape == (1, dc.shape[0])
        # 状态推进：h/c 被更新
        assert state2.h[0].shape == state.h[0].shape

    def test_multistep_runs(self):
        model, _, _, dc, _ = _assemble()
        model.eval()
        state = model.init_inference_state(torch.device("cpu"))
        for _ in range(8):
            out, state = model.step(torch.randn(1, 3), state)
        assert out.shape == (1, dc.shape[0])
        assert torch.isfinite(out).all()


class TestStepWrapper:
    def test_wrapper_matches_eager_step(self):
        # 有状态步包装的 forward 应与 surrogate.step 等价（同一 h/c）
        model, _, _, dc, _ = _assemble()
        model.eval()
        wrapper = FieldSurrogateStepWrapper(model).eval()
        state = model.init_inference_state(torch.device("cpu"))
        cond_t = torch.randn(1, 3)
        # 摊平 h/c 为 h_0,c_0,h_1,c_1,...
        hc = []
        for h, c in zip(state.h, state.c):
            hc += [h, c]
        with torch.no_grad():
            field_w = wrapper(cond_t, *hc)[0]
            field_e, _ = model.step(cond_t, state)
        assert torch.allclose(field_w, field_e, atol=1e-5)
        assert field_w.shape == (1, dc.shape[0])

    def test_step_wrapper_onnx_roundtrip(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import onnx  # noqa: F401

        model, _, _, dc, _ = _assemble()
        model.eval()
        wrapper = FieldSurrogateStepWrapper(model).eval()
        dummies = wrapper.dummy_inputs()
        path = tmp_path / "field_step.onnx"
        torchscript_export(
            wrapper, dummies, str(path),
            input_names=wrapper.input_names(), output_names=wrapper.output_names(),
            opset_version=18, dynamo=False,
        )
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feeds = {n: d.numpy() for n, d in zip(wrapper.input_names(), dummies)}
        got = sess.run(None, feeds)
        with torch.no_grad():
            ref = wrapper(*dummies)
        assert np.abs(got[0] - ref[0].numpy()).max() < 1e-4
        assert got[0].shape == (1, dc.shape[0])


class TestONNXFriendly:
    def test_reconstruct_matches_onnx(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        import onnx  # noqa: F401

        model, _, _, dc, _ = _assemble()
        model.eval()

        class _Recon(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, cond):
                return self.m.reconstruct(cond)

        dummy = torch.randn(1, 20, 3)
        path = tmp_path / "field.onnx"
        recon = _Recon(model).eval()                  # eval：关 dropout，导出推理图
        torchscript_export(
            recon, (dummy,), str(path),
            input_names=["cond"], output_names=["field"],
            dynamic_axes={"cond": {0: "b", 1: "t"}, "field": {0: "b", 1: "t"}},
            opset_version=18, dynamo=False,
        )
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        x = torch.randn(2, 20, 3)
        got = sess.run(None, {"cond": x.numpy()})[0]
        with torch.no_grad():
            ref = model.reconstruct(x).numpy()
        assert np.abs(got - ref).max() < 1e-4


class TestLearnability:
    def test_coeff_regression_learns(self):
        # 系数空间监督训练应降损：cond→coeff 可学
        model, _, cc, _, snaps = _assemble(cond_dim=3, n_modes=4)
        # 造 (cond_seq, coarse_field_seq)：cond 线性映射到模态幅值 + 噪声
        g = torch.Generator().manual_seed(1)
        B, T = 8, 20
        cond = torch.randn(B, T, 3, generator=g)
        W = torch.randn(3, 4, generator=g)
        coeff_true = cond @ W                                  # (B,T,4)
        coarse = model.pod.decode(coeff_true)                 # (B,T,D_coarse)
        target = model.encode_field(coarse)                  # (B,T,4)
        opt = torch.optim.Adam(model.lstm.parameters(), lr=1e-2)
        model.train()
        losses = []
        for _ in range(60):
            opt.zero_grad()
            pred = model(cond)
            loss = torch.nn.functional.mse_loss(pred, target)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < 0.5 * losses[0], (losses[0], losses[-1])


class TestValidation:
    def test_rbf_source_mismatch_raises(self):
        cc = _grid(5)
        dc = _grid(9)
        snaps = _snapshots(cc, n_snap=80)
        from dsnnml.models.reduction import PODReducer, RBFLifter
        pod, _ = PODReducer.fit(snaps, n_modes=4)
        # RBF 源维故意取错（6²≠5²）
        rbf, _ = RBFLifter.fit(_grid(6), dc, c=0.3)
        cfg = FieldSurrogateConfig(
            cond_dim=3, pod_modes=4, coarse_dim=cc.shape[0],
            dense_dim=dc.shape[0], coord_dim=2,
        )
        with pytest.raises(ValueError, match="RBF 源节点"):
            FieldSurrogate(cfg, pod, rbf)


class TestMultiVarChannels:
    """IF-01 口径甲：FieldSurrogate 每节点 n_vars 通道（Pt/Tt/W/α）。"""

    def test_assemble_and_reconstruct_channels(self):
        n_vars = 4
        cc = _grid(5)                              # 25 粗节点
        dc = _grid(9)                              # 81 稠密节点
        s_nodes = cc.shape[0]
        # 多变量快照：node-major 扁平 (N, S_nodes*n_vars)
        base = _snapshots(cc, n_snap=120)          # (120, 25)
        snaps = torch.stack([base * (1.0 + 0.3 * v) for v in range(n_vars)], dim=-1)
        snaps = snaps.reshape(120, s_nodes * n_vars)   # node-major: (120, 100)
        model, rep = FieldSurrogate.assemble(
            snaps, cc, dc, cond_dim=3, n_vars=n_vars, n_modes=6,
            hidden_dims=[32, 32], seq_len=16,
        )
        assert model.config.n_vars == 4
        assert rep.coarse_dim == s_nodes * n_vars  # 100
        assert rep.dense_dim == dc.shape[0] * n_vars  # 81*4=324
        cond = torch.randn(2, 16, 3)
        flat = model.reconstruct(cond)
        ch = model.reconstruct_channels(cond)
        assert flat.shape == (2, 16, 324)
        assert ch.shape == (2, 16, 81, 4)          # (B,T,G_nodes,n_vars)
        assert torch.isfinite(ch).all()

    def test_multivar_step_wrapper_onnx(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        n_vars = 3
        cc, dc = _grid(4), _grid(7)
        s = cc.shape[0]
        base = _snapshots(cc, n_snap=100)
        snaps = torch.stack([base + v for v in range(n_vars)], dim=-1).reshape(100, s * n_vars)
        model, _ = FieldSurrogate.assemble(
            snaps, cc, dc, cond_dim=3, n_vars=n_vars, n_modes=5, hidden_dims=[24], seq_len=12,
        )
        model.eval()
        wrapper = FieldSurrogateStepWrapper(model).eval()
        dummies = wrapper.dummy_inputs()
        path = tmp_path / "fs_mv.onnx"
        torchscript_export(wrapper, dummies, str(path),
                          input_names=wrapper.input_names(), output_names=wrapper.output_names(),
                          opset_version=18, dynamo=False)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feeds = {n: d.numpy() for n, d in zip(wrapper.input_names(), dummies)}
        got = sess.run(None, feeds)
        with torch.no_grad():
            ref = wrapper(*dummies)
        assert got[0].shape == (1, dc.shape[0] * n_vars)   # 49*3=147
        assert np.abs(got[0] - ref[0].numpy()).max() < 1e-4
