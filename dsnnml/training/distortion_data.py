# dsnnml/training/distortion_data.py
"""
合成「进气畸变」数据生成器（Phase 3，真实 Parquet 接入前自造数据）。

为什么放进包里：训练脚本（train_gnn_baseline）与服务执行体（runner 的辅助代理轨）
都要造同一款「全局条件 → 畸变场」样本来跑通 POD→GNN 链路；把生成器收敛到包内
单一出处，避免脚本与服务各持一份拷贝（也避免包反向依赖 scripts/）。

物理直觉：插板在某周向角 baffle_opening_theta 处遮挡进气，造一个周向 von-Mises
状的畸变包（强度 ∝ DPCP·开度，包宽由开度调制），叠加 DPTOT 驱动的二阶谐波与
径向梯度。场低秩、光滑，可被 POD 压成少数模态、可被 GNN 在固定环面图上学习。

节点顺序与 models.gnn_topology.build_annulus_graph 严格一致（idx = i*n_sectors + j），
保证 GNN 节点位置编码与本生成器的场列一一对应。
"""

from __future__ import annotations

import typing as _typing

import torch


def node_angles(n_rings: int, n_sectors: int) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    """返回与 build_annulus_graph 同序的 (径向归一化半径 r_node, 周向角 th_node)。"""
    rings, sectors = [], []
    for i in range(n_rings):
        for j in range(n_sectors):
            rings.append((i + 0.5) / n_rings)
            sectors.append(2.0 * torch.pi * j / n_sectors)
    return torch.tensor(rings), torch.tensor(sectors)


def area_weights(n_rings: int, n_sectors: int) -> torch.Tensor:
    """AIP 环面各节点的归一化环带面积权重 a_i（Σ a_i = 1）。

    第 i 圈半径 r_i=(i+0.5)/n_rings，该圈一个扇区的环带面积 ∝ r_i·Δr·Δθ，故面积权重
    ∝ r_i（同圈各扇区等权）。物理含义：质量流量加权时外圈占比更大。供畸变场的
    「面积加权积分」类守恒约束（质量守恒）与误差度量使用。节点序与 build_annulus_graph
    及 node_angles 严格一致。
    """
    r_node, _ = node_angles(n_rings, n_sectors)
    w = r_node.clone()
    return w / w.sum()


def synth_cond_field(
    n_samples: int,
    n_rings: int,
    n_sectors: int,
    noise: float = 0.01,
    seed: int = 0,
    deviation: bool = False,
    return_clean: bool = False,
):
    """
    合成「全局条件 → 畸变场」样本。

    cond = [baffle_position_x, baffle_opening_theta, DPCP, DPTOT]（与 distortion.yaml
    的 auxiliary.input_spec 同序）。返回 (conds (M,4), fields (M,N))，N=n_rings×n_sectors。

    deviation=True：把每个样本减去其**面积加权均值**，得物理意义上的「畸变偏差场」
      （相对进气面质量流量加权平均的偏差），其面积加权积分恒为零——供质量守恒型 PINN
      约束使用。默认 False 保持既有契约不变（POD→GNN 主链路、smoke test 等不受影响）。
    return_clean=True：额外返回**无噪声**的干净场（同一确定性信号），用于评估对真值场
      的泛化（PINN 物理正则去噪后对干净场的 R² 不应退化）。返回 (conds, noisy, clean)。
    """
    g = torch.Generator().manual_seed(seed)
    r_node, th_node = node_angles(n_rings, n_sectors)
    n_nodes = r_node.numel()

    baffle_x = 0.3 + 0.7 * torch.rand(n_samples, 1, generator=g)         # 开度 [0.3,1]
    baffle_th = 2.0 * torch.pi * torch.rand(n_samples, 1, generator=g)   # 周向位置
    dpcp = 0.5 + torch.rand(n_samples, 1, generator=g)                   # 周向畸变指数
    dptot = torch.rand(n_samples, 1, generator=g)                        # 总压畸变指数
    conds = torch.cat([baffle_x, baffle_th, dpcp, dptot], dim=1)         # (M,4)

    th = th_node.unsqueeze(0)                                            # (1,N)
    kappa = 2.0 + 6.0 * baffle_x                                         # 包宽随开度变
    bump = torch.exp(kappa * (torch.cos(th - baffle_th) - 1.0))         # (M,N) von-Mises 状
    clean = (
        dpcp * baffle_x * bump
        + 0.3 * dptot * torch.cos(2.0 * th)
        + 0.2 * (r_node.unsqueeze(0) - 0.5) * dpcp
    )
    noisy = clean
    if noise:
        noisy = clean + torch.randn(n_samples, n_nodes, generator=g) * noise

    if deviation:
        a = area_weights(n_rings, n_sectors).unsqueeze(0)               # (1,N)
        clean = clean - (clean * a).sum(dim=1, keepdim=True)
        noisy = noisy - (noisy * a).sum(dim=1, keepdim=True)

    if return_clean:
        return conds, noisy, clean
    return conds, noisy
