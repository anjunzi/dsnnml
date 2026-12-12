# tests/models/test_gnn_topology.py
"""GNNTopologyModel 单元测试：拓扑/前馈/POD 耦合/可学习/无状态 step/ONNX 友好。"""
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.gnn_topology import (
    GATNeighborLayer,
    GNNTopologyConfig,
    GNNTopologyModel,
    build_annulus_graph,
    build_neighbor_index,
)
from dsnnml.models.reduction import PODReducer


def _make_model(n_rings=4, n_sectors=6, cond_dim=4, pod_modes=5, **kw):
    cfg = GNNTopologyConfig(
        n_rings=n_rings, n_sectors=n_sectors,
        cond_dim=cond_dim, pod_modes=pod_modes, **kw,
    )
    return GNNTopologyModel(cfg), cfg


def _lowrank_field(n, d, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    b, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
    coeffs = torch.randn(n, k, generator=g) * torch.linspace(5, 1, k)
    coeffs = coeffs - coeffs.mean(dim=0)
    mean = torch.randn(d, generator=g)
    return mean + coeffs @ b.t()


class TestTopology:
    def test_graph_shapes(self):
        g = build_annulus_graph(n_rings=4, n_sectors=6)
        assert g.adjacency.shape == (24, 24)
        assert g.node_pos.shape == (24, 3)

    def test_adjacency_row_normalized(self):
        # 每个节点至少有 2 个周向邻居 → 行和恒为 1（均值聚合）
        g = build_annulus_graph(n_rings=4, n_sectors=6)
        assert torch.allclose(g.adjacency.sum(dim=1), torch.ones(24), atol=1e-6)

    def test_circumferential_wrap(self):
        # 单圈：扇区 0 与扇区 n_sectors-1 相邻（环向环绕）
        g = build_annulus_graph(n_rings=1, n_sectors=5)
        assert g.adjacency[0, 4] > 0 and g.adjacency[0, 1] > 0

    def test_node_pos_unit_circle(self):
        # 位置编码后两维是 (sinθ, cosθ)，模长为 1
        g = build_annulus_graph(n_rings=3, n_sectors=8)
        rho = g.node_pos[:, 1] ** 2 + g.node_pos[:, 2] ** 2
        assert torch.allclose(rho, torch.ones(24), atol=1e-5)


class TestForward:
    def test_coeff_shape(self):
        model, cfg = _make_model()
        cond = torch.randn(7, cfg.cond_dim)
        assert model(cond).shape == (7, cfg.pod_modes)

    def test_default_field_dim_equals_nodes(self):
        model, _ = _make_model(n_rings=4, n_sectors=6)
        assert model.field_dim == 24


class TestPODCoupling:
    def test_attach_and_reconstruct_shape(self):
        model, cfg = _make_model(n_rings=4, n_sectors=6, pod_modes=5)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        cond = torch.randn(3, cfg.cond_dim)
        assert model.reconstruct(cond).shape == (3, 24)

    def test_reconstruct_equals_decode_of_forward(self):
        model, cfg = _make_model(pod_modes=5)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        model.eval()                                    # 关 dropout，两次前馈一致
        cond = torch.randn(4, cfg.cond_dim)
        coeff = model(cond)
        assert torch.allclose(model.reconstruct(cond), reducer.decode(coeff), atol=1e-5)

    def test_attach_pod_mode_mismatch_raises(self):
        model, _ = _make_model(pod_modes=5)
        field = _lowrank_field(n=200, d=24, k=4)
        reducer, _ = PODReducer.fit(field, n_modes=4)   # 4 ≠ 5
        with pytest.raises(ValueError, match="模态数"):
            model.attach_pod(reducer)

    def test_attach_pod_field_dim_mismatch_raises(self):
        model, _ = _make_model(n_rings=4, n_sectors=6, pod_modes=5)  # field_dim=24
        field = _lowrank_field(n=200, d=30, k=5)        # D=30 ≠ 24
        reducer, _ = PODReducer.fit(field, n_modes=5)
        with pytest.raises(ValueError, match="场维"):
            model.attach_pod(reducer)


class TestLearnability:
    def test_overfits_synthetic_map(self):
        # 固定随机线性映射 cond→系数，GNN 应能拟合（梯度通畅、损失下降）
        torch.manual_seed(0)
        model, cfg = _make_model(pod_modes=5, hidden_dim=32, dropout=0.0)
        model.train()
        w = torch.randn(cfg.cond_dim, cfg.pod_modes)
        cond = torch.randn(128, cfg.cond_dim)
        target = cond @ w
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        loss_fn = torch.nn.MSELoss()
        first = None
        for _ in range(150):
            opt.zero_grad()
            loss = loss_fn(model(cond), target)
            loss.backward()
            opt.step()
            if first is None:
                first = loss.item()
        assert loss.item() < first * 0.3   # 损失显著下降


class TestInferenceContract:
    def test_step_stateless_returns_field(self):
        model, cfg = _make_model(pod_modes=5)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        model.eval()
        x_t = torch.randn(1, cfg.cond_dim)
        y, state = model.step(x_t, model.init_inference_state(torch.device("cpu")))
        assert y.shape == (1, 24)
        assert state is None

    def test_step_without_pod_returns_coeffs(self):
        model, cfg = _make_model(pod_modes=5)
        model.eval()
        x_t = torch.randn(1, cfg.cond_dim)
        y, _ = model.step(x_t, None)
        assert y.shape == (1, 5)


class TestGATAggregator:
    """二期稀疏邻域多头图注意力：索引/形状/邻域归一化/可学习/无状态/ONNX。"""

    def test_neighbor_index_matches_adjacency(self):
        g = build_annulus_graph(n_rings=4, n_sectors=6)
        idx, mask = build_neighbor_index(n_rings=4, n_sectors=6)
        n = 24
        assert idx.shape[0] == n and mask.shape[0] == n
        assert idx.shape == mask.shape
        # 自环：每个节点的首个邻居是自己
        assert torch.all(idx[:, 0] == torch.arange(n))
        # 有效（mask=0）邻居集合 == 邻接非零位 ∪ {自身}
        for node in (0, 5, 12, 23):
            valid = idx[node][mask[node] == 0.0].tolist()
            expect = set(torch.nonzero(g.adjacency[node] > 0).flatten().tolist()) | {node}
            assert set(valid) == expect

    def test_layer_output_shape_and_finite(self):
        idx, mask = build_neighbor_index(n_rings=3, n_sectors=8)
        layer = GATNeighborLayer(in_dim=16, out_dim=32, n_heads=4)
        h = torch.randn(5, 24, 16)
        out = layer(h, idx, mask)
        assert out.shape == (5, 24, 32)
        assert torch.isfinite(out).all()

    def test_attention_normalizes_over_neighbors(self):
        # 注意力权重应只在有效邻居上分布且归一化为 1，padding 位权重为 0。
        torch.manual_seed(0)
        idx, mask = build_neighbor_index(n_rings=3, n_sectors=8)
        layer = GATNeighborLayer(in_dim=8, out_dim=8, n_heads=2)
        h = torch.randn(2, 24, 8)
        v = layer.proj(h).view(2, 24, 2, 4)
        v_nbr = v[:, idx]
        s_self = (v * layer.attn_src).sum(-1)
        s_nbr = (v_nbr * layer.attn_dst).sum(-1)
        e = layer.leaky(s_self.unsqueeze(2) + s_nbr) + mask.unsqueeze(0).unsqueeze(-1)
        alpha = torch.softmax(e, dim=2)                 # (B,N,K,H)
        # 在 K 个邻居上归一化为 1
        assert torch.allclose(alpha.sum(dim=2), torch.ones(2, 24, 2), atol=1e-5)
        # padding 位（mask=-inf）权重为 0：取一个被补齐的边界节点（度<K）
        deg = (mask == 0.0).sum(dim=1)
        pad_node = int(torch.nonzero(deg < mask.shape[1])[0])
        pad_cols = mask[pad_node] == float("-inf")
        assert torch.all(alpha[:, pad_node, pad_cols, :] < 1e-6)

    def test_gat_model_forward_shape(self):
        model, cfg = _make_model(
            n_rings=4, n_sectors=6, pod_modes=5,
            hidden_dim=32, aggregator="gat", n_heads=4,
        )
        cond = torch.randn(7, cfg.cond_dim)
        assert model(cond).shape == (7, 5)
        assert hasattr(model, "nbr_idx") and hasattr(model, "nbr_mask")

    def test_heads_must_divide_hidden(self):
        with pytest.raises(ValueError, match="整除"):
            _make_model(hidden_dim=30, aggregator="gat", n_heads=4)

    def test_unknown_aggregator_raises(self):
        with pytest.raises(ValueError, match="aggregator"):
            _make_model(aggregator="foo")

    def test_gat_overfits_synthetic_map(self):
        # GAT 通路梯度通畅：固定线性映射 cond→系数应可拟合。
        torch.manual_seed(0)
        model, cfg = _make_model(
            pod_modes=5, hidden_dim=32, dropout=0.0,
            aggregator="gat", n_heads=4,
        )
        model.train()
        w = torch.randn(cfg.cond_dim, cfg.pod_modes)
        cond = torch.randn(128, cfg.cond_dim)
        target = cond @ w
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        loss_fn = torch.nn.MSELoss()
        first = None
        for _ in range(150):
            opt.zero_grad()
            loss = loss_fn(model(cond), target)
            loss.backward()
            opt.step()
            if first is None:
                first = loss.item()
        assert loss.item() < first * 0.3

    def test_gat_step_stateless_returns_field(self):
        model, cfg = _make_model(pod_modes=5, hidden_dim=32, aggregator="gat", n_heads=4)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        model.eval()
        x_t = torch.randn(1, cfg.cond_dim)
        y, state = model.step(x_t, None)
        assert y.shape == (1, 24)
        assert state is None

    def test_gat_onnx_reconstruct_matches_torch(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        model, cfg = _make_model(pod_modes=5, hidden_dim=32, aggregator="gat", n_heads=4)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        model.eval()

        class _ReconWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, cond):
                return self.m.reconstruct(cond)

        wrap = _ReconWrap(model).eval()
        cond = torch.randn(3, cfg.cond_dim)
        with torch.no_grad():
            y_torch = wrap(cond)

        path = tmp_path / "gat.onnx"
        torchscript_export(
            wrap, (cond,), str(path),
            input_names=["cond"], output_names=["field"],
            dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(path)))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"cond": cond.numpy()})[0]
        assert torch.allclose(y_torch, torch.from_numpy(y_onnx), atol=1e-5)


class TestONNXFriendly:
    def test_onnx_reconstruct_matches_torch(self, tmp_path):
        onnx = pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")

        model, cfg = _make_model(pod_modes=5)
        field = _lowrank_field(n=200, d=24, k=5)
        reducer, _ = PODReducer.fit(field, n_modes=5)
        model.attach_pod(reducer)
        model.eval()

        class _ReconWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, cond):
                return self.m.reconstruct(cond)

        wrap = _ReconWrap(model).eval()
        cond = torch.randn(3, cfg.cond_dim)
        with torch.no_grad():
            y_torch = wrap(cond)

        path = tmp_path / "gnn.onnx"
        torchscript_export(
            wrap, (cond,), str(path),
            input_names=["cond"], output_names=["field"],
            dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(path)))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"cond": cond.numpy()})[0]
        assert torch.allclose(y_torch, torch.from_numpy(y_onnx), atol=1e-5)


class TestMultiVarChannels:
    """IF-01 口径甲：每节点 n_vars 个界面变量（Pt/Tt/W/α）。"""

    def test_field_dim_is_nodes_times_nvars(self):
        model, cfg = _make_model(n_rings=4, n_sectors=6, pod_modes=5, n_vars=4)
        assert model.n_nodes == 24
        assert model.field_dim == 24 * 4          # 96
        assert model.n_vars == 4

    def test_reconstruct_channels_shape(self):
        model, _ = _make_model(n_rings=4, n_sectors=6, pod_modes=5, n_vars=4)
        model.eval()                              # 关 dropout，两次 reconstruct 一致
        d = model.field_dim                       # 96
        reducer, _ = PODReducer.fit(_lowrank_field(120, d, 5), n_modes=5)
        model.attach_pod(reducer)
        cond = torch.randn(3, 4)
        flat = model.reconstruct(cond)
        ch = model.reconstruct_channels(cond)
        assert flat.shape == (3, 96)
        assert ch.shape == (3, 24, 4)             # (B, N, n_vars)
        # 通道展开与扁平一致（node-major）
        assert torch.allclose(ch.reshape(3, 96), flat, atol=1e-6)

    def test_nvars1_backward_compatible(self):
        model, _ = _make_model(n_rings=3, n_sectors=4, pod_modes=4)   # n_vars 默认 1
        assert model.field_dim == 12 and model.n_vars == 1
        reducer, _ = PODReducer.fit(_lowrank_field(80, 12, 4), n_modes=4)
        model.attach_pod(reducer)
        cond = torch.randn(2, 4)
        assert model.reconstruct(cond).shape == (2, 12)
        assert model.reconstruct_channels(cond).shape == (2, 12, 1)
