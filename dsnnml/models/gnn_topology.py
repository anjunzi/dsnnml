# dsnnml/models/gnn_topology.py
"""
GNNTopologyModel —— Phase 3 进气畸变场的拓扑代理模型（与 POD 耦合，ONNX 友好）。

动机（见 configs/subjects/distortion.yaml 的 auxiliary 规格）：给定插板几何
（baffle_position_x / baffle_opening_theta）与畸变指数（DPCP / DPTOT），在 AIP
（气动交界面）空间网格上重建整个畸变场。直接回归数千节点的全场既慢又难 ONNX 导出。

设计（沿用 POD 的「在线路径纯 matmul」哲学，不引入自定义算子）：
  · 固定拓扑：AIP 环面网格（径向 n_rings × 周向 n_sectors），邻接是设计期常量，
    烘焙为 buffer；GraphSAGE-mean 的邻域聚合退化为一次稠密 matmul `Â @ H`。
  · 低维输出：GNN 读出 r 个 **POD 系数**（r≪D），而非数千维全场；挂载已拟合的
    POD 基后，`reconstruct = decode(forward)` 在同一张 ONNX 图里完成 cond→系数→全场，
    全程 MatMul/Relu/Softmax-free，契合 FMU p99<500µs 预算。
  · 聚合方式 aggregator（默认 sage，生产路径）：
      - "sage"：GraphSAGE-mean，邻域均值=一次稠密 matmul `Â@H`，**192 节点 ONNX p99≈255µs**，
        稳进 FMU 实时预算，全场 R²≈0.984，是生产默认。
      - "gat" ：稀疏邻域多头注意力（二期），ONNX 原生（Gather/Softmax，无自定义算子）。
        **延迟实测结论**：注意力的 5D 逐元素归约（Mul/Add/Softmax/ReduceSum）在 ORT/CPU 上
        有固定算子分发开销，与 FLOPs 无关——故缩小 hidden/层数无效（hid16/L1 仍 ~640µs）。
        192 节点 p99≈1.6–2.4ms（超预算 3–5×）；全宽 GAT 唯有节点数 ≤24（3×8）才进 500µs。
        einsum 改写更慢（ORT Einsum 内核劣化），已排除。**故 GAT 仅作可选项**（粗分辨率/
        离线/未来硬件），当前生产默认仍用 sage@192。上述延迟来自历史合成基准，只用于结构
        选型；目标硬件必须重新验收，产品状态见根目录《组件开发台账》。

两段式协作：
  离线  PODReducer.fit(field_snapshots) → basis(D×r)；GNN 在 r 维系数空间监督训练
  在线  cond ─GNN─▶ ĉ(r) ─POD.decode─▶ distortion_field(D)，纯前馈、无状态
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn


@dataclass
class GNNTopologyConfig:
    # ── 拓扑规格（AIP 环面网格）────────────────────────────────
    n_rings: int = 8                       # 径向圈数
    n_sectors: int = 24                    # 周向扇区数（节点数 N = n_rings × n_sectors）

    # ── 接口规格 ──────────────────────────────────────────────
    cond_dim: int = 4                      # 全局条件维：baffle_x/θ + DPCP/DPTOT
    pod_modes: int = 12                    # 输出 POD 系数个数 r
    n_vars: int = 1                        # 每节点界面变量数（IF-01 口径甲：4=Pt/Tt/W/α）
    field_dim: int | None = None           # 重建全场维 D（默认 = N×n_vars；挂载 POD 时校验）
    input_variables: list[str] = field(default_factory=list)
    output_variables: list[str] = field(default_factory=list)

    # ── 架构参数 ──────────────────────────────────────────────
    hidden_dim: int = 64
    n_layers: int = 3
    dropout: float = 0.1

    # ── 聚合方式 ──────────────────────────────────────────────
    # "sage"：GraphSAGE-mean（生产默认，邻域均值=一次 matmul，192 节点 p99≈255µs）
    # "gat" ：稀疏邻域多头注意力（二期，Gather/Softmax，ONNX 原生无自定义算子）。
    #         仅作可选项：192 节点超 FMU 预算 3–5×，全宽唯 ≤24 节点进预算（见模块 docstring）。
    aggregator: str = "sage"
    n_heads: int = 8                       # GAT 多头数（须整除 hidden_dim）
    attn_leaky_slope: float = 0.2          # GAT 注意力 LeakyReLU 负斜率


class _Graph(NamedTuple):
    adjacency: torch.Tensor                # (N, N) 行归一化邻接（均值聚合）
    node_pos: torch.Tensor                 # (N, 3) 位置编码 [r_norm, sinθ, cosθ]


def build_annulus_graph(n_rings: int, n_sectors: int) -> _Graph:
    """
    构造 AIP 环面网格的固定拓扑。

    节点 (i 圈, j 扇区) 扁平化为 idx = i*n_sectors + j。邻接：
      · 径向 (i±1, j)：圈内相邻，边界圈无外/内邻
      · 周向 (i, j±1 mod n_sectors)：环向环绕（首尾相接）
    返回行归一化邻接（每行非零元等权，等价邻域均值）与节点位置编码。
    """
    n = n_rings * n_sectors
    adj = torch.zeros(n, n)
    pos = torch.zeros(n, 3)
    for i in range(n_rings):
        r_norm = (i + 0.5) / n_rings
        for j in range(n_sectors):
            idx = i * n_sectors + j
            theta = 2.0 * torch.pi * j / n_sectors
            pos[idx, 0] = r_norm
            pos[idx, 1] = torch.sin(torch.tensor(theta))
            pos[idx, 2] = torch.cos(torch.tensor(theta))
            # 周向环绕邻居
            adj[idx, i * n_sectors + (j + 1) % n_sectors] = 1.0
            adj[idx, i * n_sectors + (j - 1) % n_sectors] = 1.0
            # 径向邻居
            if i + 1 < n_rings:
                adj[idx, (i + 1) * n_sectors + j] = 1.0
            if i - 1 >= 0:
                adj[idx, (i - 1) * n_sectors + j] = 1.0
    deg = adj.sum(dim=1, keepdim=True).clamp(min=1.0)
    return _Graph(adjacency=adj / deg, node_pos=pos)


def build_neighbor_index(n_rings: int, n_sectors: int) -> tuple[torch.Tensor, torch.Tensor]:
    """构造稀疏邻域索引 (nbr_idx, nbr_mask)，供 GAT 只在真实邻居上做注意力。

    环面拓扑每个节点的邻居 = 自身 + 周向±1（环绕）+ 径向±1（边界圈缺一侧），度 ≤5。
    把邻居索引烘焙为 (N, K) 常量 buffer（K=最大度），不足 K 的用占位索引补齐并在
    nbr_mask 置 -inf（softmax 后权重为 0）。这样注意力只在 K≈5 个邻居上归一化，
    复杂度 O(N·K·H) 远低于 masked-dense 的 O(N²·H)，且全程 Gather/Softmax 为 ONNX
    原生算子（不引入自定义算子），契合 FMU p99<500µs 预算。
    """
    nbrs: list[list[int]] = []
    for i in range(n_rings):
        for j in range(n_sectors):
            idx = i * n_sectors + j
            lst = [idx]                                       # 自环优先
            jp, jm = (j + 1) % n_sectors, (j - 1) % n_sectors
            for nb in (i * n_sectors + jp, i * n_sectors + jm):
                if nb not in lst:                             # n_sectors<3 时去重
                    lst.append(nb)
            if i + 1 < n_rings:
                lst.append((i + 1) * n_sectors + j)
            if i - 1 >= 0:
                lst.append((i - 1) * n_sectors + j)
            nbrs.append(lst)

    n = n_rings * n_sectors
    k = max(len(neighbors) for neighbors in nbrs)
    idx = torch.zeros(n, k, dtype=torch.long)                 # 占位索引 0（被 mask）
    mask = torch.full((n, k), float("-inf"))
    for r, neighbors in enumerate(nbrs):
        for c, v in enumerate(neighbors):
            idx[r, c] = v
            mask[r, c] = 0.0
    return idx, mask


class GATNeighborLayer(nn.Module):
    """稀疏邻域多头图注意力（Veličković GAT），ONNX 原生、无自定义算子。

    固定环面拓扑的邻居索引烘焙为 (N, K) buffer，每个节点用 Gather 取出 ≤K 个邻居特征，
    GAT 可加打分 e = LeakyReLU(a_src·h_i + a_dst·h_j) 只在这 K 个邻居上 softmax 归一化，
    再加权求和。中间张量 (B,N,K,H,hd) 在 N=192/K≈5/H=8 时仅 ~6 万项/样本，
    比 masked-dense 的 N²·H≈30 万项小一个量级，稳守 p99<500µs 预算。
    """

    def __init__(self, in_dim: int, out_dim: int, n_heads: int, leaky_slope: float = 0.2):
        super().__init__()
        if out_dim % n_heads != 0:
            raise ValueError(f"hidden_dim {out_dim} 须整除 n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        self.proj = nn.Linear(in_dim, out_dim)
        self.attn_src = nn.Parameter(torch.empty(n_heads, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.leaky = nn.LeakyReLU(leaky_slope)

    def forward(
        self, h: torch.Tensor, nbr_idx: torch.Tensor, nbr_mask: torch.Tensor
    ) -> torch.Tensor:
        # h: (B,N,in)；nbr_idx: (N,K) long；nbr_mask: (N,K) 加性掩码
        b, n, _ = h.shape
        v = self.proj(h).view(b, n, self.n_heads, self.head_dim)     # (B,N,H,hd)
        v_nbr = v[:, nbr_idx]                                        # (B,N,K,H,hd) Gather
        s_self = (v * self.attn_src).sum(dim=-1)                     # (B,N,H)
        s_nbr = (v_nbr * self.attn_dst).sum(dim=-1)                  # (B,N,K,H)
        e = self.leaky(s_self.unsqueeze(2) + s_nbr)                  # (B,N,K,H)
        e = e + nbr_mask.unsqueeze(0).unsqueeze(-1)                  # (1,N,K,1) 广播
        alpha = torch.softmax(e, dim=2)                             # 在 K 个邻居上归一化
        out = (alpha.unsqueeze(-1) * v_nbr).sum(dim=2)              # (B,N,H,hd)
        return out.reshape(b, n, self.n_heads * self.head_dim)


class GraphSAGEMeanLayer(nn.Module):
    """
    GraphSAGE 均值聚合层：H' = W_self·H + W_neigh·(Â·H)。

    Â 为行归一化邻接（buffer），邻域均值聚合即一次稠密 matmul —— ONNX 原生。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (B, N, in)；adj: (N, N) 广播到 batch
        neigh = torch.matmul(adj, h)            # (B, N, in) 邻域均值
        return self.lin_self(h) + self.lin_neigh(neigh)


class GNNTopologyModel(nn.Module):
    """
    畸变场拓扑代理：全局条件 → 固定环面图 GraphSAGE → 读出 r 个 POD 系数。

    buffer：
      adjacency   (N, N)   行归一化邻接（设计期常量）
      node_pos    (N, 3)   节点位置编码
      field_mean  (D,)     POD 场均值（挂载后填充，否则零）
      basis       (D, r)   POD 正交基（挂载后填充，否则零）
    """

    def __init__(self, config: GNNTopologyConfig):
        super().__init__()
        self.config = config
        self.n_nodes = config.n_rings * config.n_sectors
        self.n_vars = config.n_vars
        # 重建全场维：默认 N×n_vars（口径甲：每节点 n_vars 个界面变量，扁平为 D=N·n_vars）
        self.field_dim = config.field_dim or (self.n_nodes * config.n_vars)

        g = build_annulus_graph(config.n_rings, config.n_sectors)
        self.register_buffer("adjacency", g.adjacency)
        self.register_buffer("node_pos", g.node_pos)
        # POD 基（挂载前置零，reconstruct 前需 attach_pod）
        self.register_buffer("field_mean", torch.zeros(self.field_dim))
        self.register_buffer("basis", torch.zeros(self.field_dim, config.pod_modes))
        self._pod_attached = False

        # 聚合方式：sage（默认，邻域均值）/ gat（二期，masked-dense 多头注意力）
        self._aggregator = config.aggregator
        if self._aggregator not in ("sage", "gat"):
            raise ValueError(f"未知 aggregator={config.aggregator}（仅 sage/gat）")

        in_dim = config.cond_dim + 3        # 条件 + 位置编码
        self.input_proj = nn.Linear(in_dim, config.hidden_dim)
        if self._aggregator == "gat":
            # GAT 用稀疏邻域索引（含自环）做 Gather 注意力，只在 ≤K 邻居上归一化
            nbr_idx, nbr_mask = build_neighbor_index(config.n_rings, config.n_sectors)
            self.register_buffer("nbr_idx", nbr_idx)
            self.register_buffer("nbr_mask", nbr_mask)
            self.layers = nn.ModuleList(
                GATNeighborLayer(
                    config.hidden_dim, config.hidden_dim,
                    config.n_heads, config.attn_leaky_slope,
                )
                for _ in range(config.n_layers)
            )
        else:
            self.layers = nn.ModuleList(
                GraphSAGEMeanLayer(config.hidden_dim, config.hidden_dim)
                for _ in range(config.n_layers)
            )
        self.dropout = nn.Dropout(config.dropout)
        self.readout = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.pod_modes),
        )

    # ── 训练 / 在线前馈（POD 系数空间）──────────────────────────
    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        """
        cond: (B, cond_dim) 全局条件 → (B, r) POD 系数。
        """
        b = cond.shape[0]
        pos = self.node_pos.unsqueeze(0).expand(b, -1, -1)          # (B, N, 3)
        cond_nodes = cond.unsqueeze(1).expand(b, self.n_nodes, -1)  # (B, N, cond_dim)
        h = torch.cat([cond_nodes, pos], dim=-1)
        h = self.input_proj(h)
        if self._aggregator == "gat":
            for layer in self.layers:
                h = self.dropout(torch.relu(layer(h, self.nbr_idx, self.nbr_mask)))
        else:
            for layer in self.layers:
                h = self.dropout(torch.relu(layer(h, self.adjacency)))
        pooled = h.mean(dim=1)                                       # (B, hidden) 图级读出
        return self.readout(pooled)                                 # (B, r)

    # ── POD 耦合：挂载已拟合的基，开启全场重建 ──────────────────
    def attach_pod(self, reducer) -> GNNTopologyModel:
        """
        挂载已 fit 的 PODReducer：拷贝 field_mean / basis 为 buffer，使
        reconstruct(cond) 在同一张图里输出全场。校验维度与 pod_modes 一致。
        """
        d, r = reducer.basis.shape
        if r != self.config.pod_modes:
            raise ValueError(
                f"POD 模态数 {r} 与 GNN pod_modes {self.config.pod_modes} 不一致"
            )
        if d != self.field_dim:
            raise ValueError(f"POD 场维 {d} 与 GNN field_dim {self.field_dim} 不一致")
        with torch.no_grad():
            self.field_mean.copy_(reducer.field_mean)
            self.basis.copy_(reducer.basis)
        self._pod_attached = True
        return self

    def reconstruct(self, cond: torch.Tensor) -> torch.Tensor:
        """cond → 全场重建 (B, D)：decode(forward(cond))，纯 matmul。D=N·n_vars（扁平）。"""
        coeff = self.forward(cond)
        return coeff @ self.basis.t() + self.field_mean

    def reconstruct_channels(self, cond: torch.Tensor) -> torch.Tensor:
        """cond → 面矩阵 (B, N, n_vars)：把扁平全场按「节点×变量」展开（IF-01 口径甲）。

        约定扁平布局为 node-major：[node0_var0..node0_var{V-1}, node1_var0, …]。
        n_vars=1 时退化为 (B, N, 1)，与 reconstruct 等价（仅多一维）。
        """
        flat = self.reconstruct(cond)                    # (B, N·V)
        return flat.reshape(flat.shape[0], self.n_nodes, self.n_vars)

    # ── FMU 推理契约（本模型空间无状态）────────────────────────
    def init_inference_state(self, device: torch.device) -> None:
        """畸变重建为无状态前馈，无 h/c 需维护。"""
        return None

    def step(self, x_t: torch.Tensor, state=None):
        """
        FMU 单步：x_t (1, cond_dim) → (y_t, state)。
        挂载 POD 则输出全场，否则输出系数；state 原样透传（无状态）。
        """
        y = self.reconstruct(x_t) if self._pod_attached else self.forward(x_t)
        return y, state
