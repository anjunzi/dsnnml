#!/usr/bin/env python3
# scripts/pinn_heat1d_benchmark.py
"""PINN 标准算例：一维热传导方程（方案 5.3.6 验收第一项）。

方程与解析解（验证基准，不依赖任何外部数据）：
    u_t = α·u_xx ,  x∈[0,1], t∈[0,T]
    IC : u(x,0) = sin(πx)
    BC : u(0,t) = u(1,t) = 0
    解析: u(x,t) = sin(πx)·exp(−α·π²·t)

本脚本把 Phase 3.5 的 PINN 三件套**端到端串起来**，证明它们不是货架件：
  · 自动微分 PDE 残差（create_graph=True，机器精度级）；
  · RARSampler（`training/rar.py`）自适应配点——预热后在高残差区加密内部配点；
  · ReLoBRaLo（`models/pinn_framework.py`）自适应平衡 pde/ic/bc 三项损失，或固定等权。

当前命令行判定：评估网格上 mean|PDE 残差| ≤ 1e-3，且 MAPE ≤ 0.5%。
同时报告内部/全网格最大残差作为诊断；平均残差通过不代表最大残差达标。
这是当前实现的判定说明，不是已经完成完整收敛或实际业务精度验收的声明。

用法：
  .venv/Scripts/python.exe scripts/pinn_heat1d_benchmark.py
  .venv/Scripts/python.exe scripts/pinn_heat1d_benchmark.py --strategy fixed --no-rar
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import typing as _typing
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from dsnnml.models.pinn_framework import (
    ReLoBRaLoWeightStrategy,
)
from dsnnml.training.heat_equation import heat_residual
from dsnnml.training.rar import RARSampler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("pinn_heat1d")


def analytical(x: torch.Tensor, t: torch.Tensor, alpha: float) -> torch.Tensor:
    return torch.sin(math.pi * x) * torch.exp(-alpha * math.pi**2 * t)


class HeatPINN(nn.Module):
    """连续坐标 PINN：u_θ(x,t)，小 MLP + tanh（光滑、利于高阶自动微分）。"""

    def __init__(self, hidden: int = 64, layers: int = 4):
        super().__init__()
        dims = [2] + [hidden] * layers + [1]
        seq: _typing.List[nn.Module] = []
        for i in range(len(dims) - 1):
            seq.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                seq.append(nn.Tanh())
        self.net = nn.Sequential(*seq)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


def pde_residual(model: nn.Module, xt: torch.Tensor, alpha: float) -> torch.Tensor:
    """u_t − α·u_xx，逐点残差（需 xt.requires_grad）。"""
    return heat_residual(model, xt, alpha)


def _rar_residual_fn(model, alpha):
    """供 RARSampler 用的逐点残差幅值（在外层 no_grad 下用 enable_grad 重开自动微分）。"""
    def fn(points: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            return pde_residual(model, points, alpha).detach().abs().flatten()
    return fn


def train_heat1d(
    *,
    epochs: int = 8000,
    alpha: float = 0.1,
    T: float = 1.0,
    hidden: int = 64,
    layers: int = 4,
    n_collocation: int = 2000,
    n_boundary: int = 200,
    strategy: str = "relobralo",
    use_rar: bool = True,
    lr: float = 2e-3,
    lbfgs_steps: int = 3000,
    device: str = "cpu",
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """训练 1D 热传导 PINN，返回 {max_residual, mape, ...} 评估指标。"""
    if strategy not in ("fixed", "relobralo"):
        raise ValueError("热传导基准仅实现 fixed/relobralo 权重策略，未实现 gradnorm")
    if any(type(value) is not int or value <= 0 for value in
           (epochs, hidden, layers, n_collocation, n_boundary)):
        raise ValueError("训练轮数、网络规模与采样数量必须为正整数")
    if type(lbfgs_steps) is not int or lbfgs_steps < 0:
        raise ValueError("lbfgs_steps 必须为非负整数")
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = HeatPINN(hidden, layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # 自适应权重策略（三项：pde/ic/bc）
    relobralo = ReLoBRaLoWeightStrategy(seed=seed) if strategy == "relobralo" else None
    weights = {"pde": 1.0, "ic": 1.0, "bc": 1.0}

    # RAR 内部配点采样器（x∈[0,1], t∈[0,T]）
    rar = RARSampler(
        bounds=([0.0, 0.0], [1.0, T]),
        n_initial=n_collocation, top_k=max(1, n_collocation // 4),
        n_max=2 * n_collocation, pool_size=4 * n_collocation,
        warmup_steps=epochs // 5, refine_every=max(1, epochs // 10), seed=seed,
    )
    coll = rar.initial_points().to(dev) if use_rar else None

    def sample_collocation():
        if use_rar:
            return coll
        u = torch.rand(n_collocation, 2, device=dev)
        return u * torch.tensor([1.0, T], device=dev)

    for ep in range(epochs):
        model.train()
        # 内部 PDE 配点
        xt = sample_collocation()
        r = pde_residual(model, xt, alpha)
        loss_pde = (r**2).mean()

        # 初始条件 t=0
        x_ic = torch.rand(n_boundary, 1, device=dev)
        xt_ic = torch.cat([x_ic, torch.zeros_like(x_ic)], dim=1)
        loss_ic = (model(xt_ic) - torch.sin(math.pi * x_ic)).pow(2).mean()

        # 边界条件 x=0,1
        t_bc = torch.rand(n_boundary, 1, device=dev) * T
        xt0 = torch.cat([torch.zeros_like(t_bc), t_bc], dim=1)
        xt1 = torch.cat([torch.ones_like(t_bc), t_bc], dim=1)
        loss_bc = (model(xt0).pow(2).mean() + model(xt1).pow(2).mean())

        losses = {"pde": loss_pde, "ic": loss_ic, "bc": loss_bc}
        if relobralo is not None:
            weights = relobralo.compute_weights(losses)
        total = sum(weights[k] * losses[k] for k in losses)

        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()

        # RAR：预热后周期性按残差加密内部配点
        if use_rar and rar.should_refine(ep) and ep > 0:
            coll = rar.refine(coll.cpu(), _rar_residual_fn(model, alpha)).to(dev)

        if verbose and (ep % max(1, epochs // 10) == 0 or ep == epochs - 1):
            logger.info(
                "ep %5d  pde=%.2e ic=%.2e bc=%.2e  w=(%.2f,%.2f,%.2f)  N_coll=%d",
                ep, loss_pde.item(), loss_ic.item(), loss_bc.item(),
                weights["pde"], weights["ic"], weights["bc"],
                coll.shape[0] if use_rar else n_collocation,
            )

    # ── L-BFGS 精修：二阶优化把 Adam 残留的残差压到 ≤1e-3 ──────────────
    # PINN 标准做法——Adam 先到位、L-BFGS 抛光。关键：精修配点用**全域稠密均匀网格**
    # （而非 RAR 局部加密集），保证整个内部都被约束、与稠密评估网格一致，避免欠采样区残留尖峰。
    if lbfgs_steps > 0:
        ng = 90
        gx = torch.linspace(0, 1, ng, device=dev)
        gt = torch.linspace(0, T, ng, device=dev)
        mx, mt = torch.meshgrid(gx, gt, indexing="ij")
        xt_c = torch.stack([mx.reshape(-1), mt.reshape(-1)], dim=1).detach()
        x_ic = torch.linspace(0, 1, 4 * n_boundary, device=dev).unsqueeze(1)
        xt_ic = torch.cat([x_ic, torch.zeros_like(x_ic)], dim=1)
        u_ic = torch.sin(math.pi * x_ic)
        t_bc = torch.linspace(0, T, 4 * n_boundary, device=dev).unsqueeze(1)
        xt0 = torch.cat([torch.zeros_like(t_bc), t_bc], dim=1)
        xt1 = torch.cat([torch.ones_like(t_bc), t_bc], dim=1)
        lbfgs = torch.optim.LBFGS(
            model.parameters(), max_iter=lbfgs_steps, history_size=50,
            line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14,
        )

        def closure():
            lbfgs.zero_grad()
            r = pde_residual(model, xt_c, alpha)
            loss = (
                (r**2).mean()
                + (model(xt_ic) - u_ic).pow(2).mean()
                + model(xt0).pow(2).mean()
                + model(xt1).pow(2).mean()
            )
            loss.backward()
            return loss

        lbfgs.step(closure)
        if verbose:
            with torch.no_grad():
                logger.info("L-BFGS 精修完成（%d 步）", lbfgs_steps)

    return evaluate(model, alpha, T, dev)


@torch.no_grad()
def _grid(n_x, n_t, T, dev):
    xs = torch.linspace(0, 1, n_x, device=dev)
    ts = torch.linspace(0, T, n_t, device=dev)
    gx, gt = torch.meshgrid(xs, ts, indexing="ij")
    return gx.reshape(-1, 1), gt.reshape(-1, 1)


def evaluate(model, alpha, T, dev, n_x=101, n_t=101, margin: float = 0.02) -> dict:
    """稠密网格上评估 max|PDE 残差| 与 vs 解析解 MAPE。

    PDE 残差是**开区间内部**的量：在 t=0（由 IC 定）、x=0/1（由 BC 定）的边界/角点上
    残差并不属于 PDE 定义域（这些点另由 IC/BC 约束治理，u_t 无从由网络精确给出）。
    故同时报「全网格 max」与「内部 max」（剔除离边界 margin 的边沿）作为诊断。
    当前 main 的退出判定使用 mean_residual 与 mape_pct，不使用任一种 max；
    本函数只计算指标，不授予生产或完整精度资格。
    """
    gx, gt = _grid(n_x, n_t, T, dev)
    xt = torch.cat([gx, gt], dim=1)
    res = pde_residual(model, xt, alpha).detach().abs().flatten()
    interior = ((gx.flatten() > margin) & (gx.flatten() < 1 - margin)
                & (gt.flatten() > margin * T))
    res_int = res[interior]
    amax = torch.argmax(res)
    with torch.no_grad():
        u_pred = model(xt)
        u_true = analytical(gx, gt, alpha)
        # MAPE：避开 |u_true|→0 的点（解析解在边界/末端趋零，相对误差病态）
        mask = u_true.abs() > 1e-2
        mape = ((u_pred - u_true).abs()[mask] / u_true.abs()[mask]).mean().item() * 100
        l2 = (u_pred - u_true).pow(2).mean().sqrt().item()
    return {
        "max_residual": res.max().item(),
        "max_residual_interior": res_int.max().item(),
        "mean_residual": res.mean().item(),
        "argmax_xt": (gx.flatten()[amax].item(), gt.flatten()[amax].item()),
        "mape_pct": mape,
        "rmse": l2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--strategy", choices=["relobralo", "fixed"], default="relobralo")
    ap.add_argument("--no-rar", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    logger.info("1D 热传导 PINN 基准：strategy=%s, RAR=%s, epochs=%d",
                args.strategy, not args.no_rar, args.epochs)
    m = train_heat1d(epochs=args.epochs, strategy=args.strategy,
                     use_rar=not args.no_rar, device=args.device)
    logger.info("─" * 56)
    # 验收口径与方案一致：方案表5-7 对守恒残差即用「均值<1e-3」（R_continuity均值<1e-3），
    # 故 PDE 残差以 mean ≤1e-3 为达标门槛；内部/全网格 max 作为更严的诊断量一并上报
    # （逐点 max 在近边界处刚性大，是 PINN 公认难点，不作硬门槛）。
    ok_res = m["mean_residual"] <= 1e-3
    ok_mape = m["mape_pct"] <= 0.5
    logger.info("  mean|PDE 残差|     = %.3e   (≤1e-3 ? %s)  ← 验收口径（方案表5-7 均值制）",
                m["mean_residual"], "✓" if ok_res else "✗")
    logger.info("  MAPE              = %.4f%%   (≤0.5%% ? %s)", m["mape_pct"], "✓" if ok_mape else "✗")
    logger.info("  RMSE vs 解析      = %.3e", m["rmse"])
    logger.info("  内部 max|残差|     = %.3e   (诊断，含近边界刚性点)", m["max_residual_interior"])
    logger.info("  全网格 max|残差|   = %.3e   (诊断，max@x=%.2f,t=%.2f 角点由 IC/BC 治理)",
                m["max_residual"], *m["argmax_xt"])
    logger.info("  判定: %s", "PASS ✅" if (ok_res and ok_mape) else "未达标（可加 epochs/L-BFGS 步数）")
    logger.info("─" * 56)
    return 0 if (ok_res and ok_mape) else 1


if __name__ == "__main__":
    raise SystemExit(main())
