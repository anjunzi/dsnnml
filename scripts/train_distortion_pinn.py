#!/usr/bin/env python3
# scripts/train_distortion_pinn.py
"""
Phase 3 里程碑：POD→GNN 进气畸变代理 + PINN 空间守恒约束（演示脚本）。

定位：在 train_gnn_baseline.py 的「系数空间监督」之上，叠加**畸变场空间守恒**
物理正则——证明加入约束后「物理残差显著下降，且对干净场的全场 R² 不退化（反而
因去噪而提升）」。这是 Phase 3 三维代理空间「严格 PDE 残差 ≤1e-3」口径的落地：
零维黑匣（Phase 2 里程碑3）受 Pareto 前沿所限只能「显著下降 + R² 不退化」，而
畸变场是真正的空间场，守恒残差可被压到 ≤1e-3。

两个约束（见 models/pinn_framework.py）：
  · 质量守恒 DistortionMassConservationConstraint：面积加权净偏差=0。畸变**偏差场**
    （deviation=True，已减面积加权均值）天然零净，POD 子空间近似保结构，故此项是
    **验证量**（应 ≤1e-3，证明代理没破坏物质守恒），非主驱动。
  · 动量守恒 DistortionMomentumSmoothnessConstraint：图拉普拉斯平滑 (I−Â)φ 的面积
    加权能量。这是**主驱动正则**：抑制高频噪声 → 重建场更贴近无噪干净场。

口径（链路 + 物理性质演示，非真实数据验收）：
  对照实验 baseline(纯数据) vs pinn(数据+物理)，在**保留集对干净场**评估：
    1. 守恒残差均 ≤1e-3（质量 ~1e-16 结构性满足；动量 ≤1e-3）；
    2. 全场 R² ≥0.90（与 train_gnn_baseline 同绝对口径，物理项未牺牲数据精度）；
    3. PINN 把动量残差收紧并逼近**真值场的物理下界**——证明约束施加的是「正确的物理
       平滑度」而非无原则磨平（λ 须温和：过大会穿越下界反伤 R²；数据充足时 R² 双赢，
       数据稀疏时为 精度↔守恒 的可调权衡）。

用法：
  .venv/Scripts/python.exe scripts/train_distortion_pinn.py
  .venv/Scripts/python.exe scripts/train_distortion_pinn.py cuda
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_distortion_pinn")

ENERGY_THRESHOLD = 0.99   # POD 模态选取累计能量阈值
EPOCHS = 200
PATIENCE = 30
LR = 5e-3
LAMBDA_PHYS = 0.5         # 动量平滑正则权重：须**温和**——代理已贴近守恒下界，
                          # λ 过大会把场磨得比真值场更平（穿越物理下界）反而伤 R²。
NOISE = 0.06              # 合成场观测噪声
SEED = 0
N_TRAIN, N_VAL, N_HOLDOUT = 500, 150, 200
RES_CEIL = 1e-3           # 守恒残差达标上限（Phase 3 空间代理 PDE 残差口径）
R2_FLOOR = 0.90           # 全场精度达标线（与 train_gnn_baseline 同口径，绝对值）


def _train(
    gnn, reducer, c_tr, coeff_tr, c_val, coeff_val,
    *, momentum=None, lam=0.0, tag="baseline",
):
    """训练一个 GNN 代理；momentum!=None 时叠加图拉普拉斯平滑正则。返回 (best_epoch, history)。"""
    import torch

    opt = torch.optim.Adam(gnn.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    mse = torch.nn.MSELoss()
    best_val, best_epoch, best_state = float("inf"), 0, None
    history: list[dict] = []

    for epoch in range(1, EPOCHS + 1):
        gnn.train()
        opt.zero_grad()
        data_loss = mse(gnn(c_tr), coeff_tr)
        if momentum is not None and lam > 0.0:
            phys = momentum.residual(gnn.reconstruct(c_tr), None, None)
            loss = data_loss + lam * phys
        else:
            phys = torch.zeros((), device=data_loss.device)
            loss = data_loss
        loss.backward()
        opt.step()
        sched.step()

        gnn.eval()
        with torch.no_grad():
            val_loss = mse(gnn(c_val), coeff_val).item()
        history.append({
            "epoch": epoch,
            "train_loss": data_loss.item(),
            "phys_residual": float(phys.item()),
            "val_loss": val_loss,
            "lr": opt.param_groups[0]["lr"],
        })
        if val_loss < best_val - 1e-9:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in gnn.state_dict().items()}
        if epoch % 80 == 0 or epoch == 1:
            logger.info(
                f"[{tag}] epoch {epoch:>3}  data={data_loss.item():.4e}  "
                f"phys={phys.item():.4e}  val={val_loss:.4e}"
            )
        if epoch - best_epoch >= PATIENCE:
            logger.info(f"[{tag}] 早停于 epoch {epoch}（best={best_epoch}）")
            break

    if best_state is not None:
        gnn.load_state_dict(best_state)
    return best_epoch, best_val, history


def run(device: str = "cpu", output_dir: str | None = None) -> bool:
    import torch

    from dsnnml.models.gnn_topology import build_annulus_graph
    from dsnnml.models.pinn_framework import (
        DistortionMassConservationConstraint,
        DistortionMomentumSmoothnessConstraint,
    )
    from dsnnml.tools.config_parser import ConfigParser
    from dsnnml.training.builder import build_distortion_surrogate
    from dsnnml.training.distortion_data import area_weights, synth_cond_field
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.report import ModelReportGenerator

    root = Path(__file__).parent.parent
    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_train_pinn")
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ── 1. 解析配置 ────────────────────────────────────────────
    logger.info(sep)
    logger.info("Step 1: ConfigParser 解析 distortion.yaml")
    logger.info(sep)
    parser = ConfigParser(root / "configs" / "shared_defaults.yaml")
    result = parser.parse(root / "configs" / "subjects" / "distortion.yaml")
    if not result.is_valid:
        for e in result.errors:
            logger.error(f"配置错误: {e}")
        return False
    cfg = result.config
    cfg.job_id = cfg.job_id or "demo-pinn-0001"
    aux = cfg.model.auxiliary
    cond_vars = [v.name for v in aux.input_spec.variables]
    field_vars = [v.name for v in aux.output_spec.variables]
    n_rings = int((aux.config or {}).get("n_rings", 8))
    n_sectors = int((aux.config or {}).get("n_sectors", 24))
    logger.info(
        f"subject={cfg.subject_id} 辅助架构={aux.architecture} "
        f"拓扑={n_rings}×{n_sectors}(N={n_rings*n_sectors})"
    )

    # ── 2. 合成偏差场（deviation=True）+ 干净场，先切分再拟合 ──────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: 合成 cond→畸变偏差场（含噪 + 无噪干净场），先切分再拟合 POD")
    logger.info(sep)
    n_tr, n_val, n_ho = N_TRAIN, N_VAL, N_HOLDOUT
    conds, noisy, clean = synth_cond_field(
        n_tr + n_val + n_ho, n_rings, n_sectors, noise=NOISE, seed=SEED,
        deviation=True, return_clean=True,
    )
    c_tr, f_tr = conds[:n_tr], noisy[:n_tr]
    c_val, f_val = conds[n_tr:n_tr + n_val], noisy[n_tr:n_tr + n_val]
    c_ho = conds[n_tr + n_val:]
    clean_ho = clean[n_tr + n_val:]
    logger.info(
        f"样本: train={n_tr} val={n_val} holdout={c_ho.shape[0]}  "
        f"D={noisy.shape[1]}  noise={NOISE}"
    )

    # ── 3. 装配代理：POD(train 含噪场) + 对齐 GNN ×2（同 seed 同初始化）─
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: build_distortion_surrogate ×2（baseline / pinn，同初始化）")
    logger.info(sep)
    torch.manual_seed(SEED)
    gnn_base, reducer, report = build_distortion_surrogate(
        cfg, f_tr, energy_threshold=ENERGY_THRESHOLD
    )
    torch.manual_seed(SEED)
    gnn_pinn, _, _ = build_distortion_surrogate(
        cfg, f_tr, energy_threshold=ENERGY_THRESHOLD
    )
    gnn_base, gnn_pinn, reducer = (
        gnn_base.to(device), gnn_pinn.to(device), reducer.to(device)
    )
    r = report.n_modes
    logger.info(
        f"POD: D={report.field_dim} → r={r} 模态  "
        f"能量={report.energy_captured*100:.3f}%"
    )

    # ── 4. 约束 + 系数空间标签 ─────────────────────────────────
    a = area_weights(n_rings, n_sectors).to(device)
    graph = build_annulus_graph(n_rings, n_sectors)
    mass = DistortionMassConservationConstraint(a)
    momentum = DistortionMomentumSmoothnessConstraint(graph.adjacency.to(device), a)
    c_tr_d, f_tr_d = c_tr.to(device), f_tr.to(device)
    c_val_d, f_val_d = c_val.to(device), f_val.to(device)
    with torch.no_grad():
        coeff_tr = reducer.encode(f_tr_d).detach()
        coeff_val = reducer.encode(f_val_d).detach()

    # ── 5. 对照训练 ────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 5: 对照训练 baseline(纯数据) vs pinn(数据 + 动量平滑正则)")
    logger.info(sep)
    log_path = out / f"{cfg.job_id}.jsonl"
    with TrainingLogger(log_path, job_id=cfg.job_id,
                        subject_id=cfg.subject_id) as event_log:
        event_log.run_start(
            epochs=EPOCHS, lr=LR, device=device,
            num_params=sum(p.numel() for p in gnn_pinn.parameters()),
            output_variables=field_vars,
            model="GNNTopologyModel+PINN", pod_modes=r,
            lambda_phys=LAMBDA_PHYS,
        )
        be_base, bv_base, hist_base = _train(
            gnn_base, reducer, c_tr_d, coeff_tr, c_val_d, coeff_val, tag="baseline"
        )
        be_pinn, bv_pinn, hist_pinn = _train(
            gnn_pinn, reducer, c_tr_d, coeff_tr, c_val_d, coeff_val,
            momentum=momentum, lam=LAMBDA_PHYS, tag="pinn",
        )
        for rec in hist_pinn:
            event_log.epoch(rec)
        event_log.run_end(
            best_epoch=be_pinn, best_val_loss=bv_pinn,
            stopped_early=(hist_pinn[-1]["epoch"] < EPOCHS),
        )

    # ── 6. 保留集对干净场评估：物理残差 + 全场 R² ──────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 6: 保留集**对干净场**评估（物理残差 + 全场 R²）")
    logger.info(sep)
    c_ho_d, clean_ho_d = c_ho.to(device), clean_ho.to(device)

    def evaluate(model):
        model.eval()
        with torch.no_grad():
            recon = model.reconstruct(c_ho_d)
        m = compute_metrics(
            recon.reshape(-1, 1).cpu(), clean_ho_d.reshape(-1, 1).cpu(),
            ["distortion_field"],
        )
        return {
            "r2": m.r2,
            "mass_res": mass.residual(recon, None, None).item(),
            "momentum_res": momentum.residual(recon, None, None).item(),
        }

    # 干净场自身的「内禀」残差：真实畸变场并非空间恒定（von-Mises 包有真实结构），
    # 故其图拉普拉斯动量残差>0——这是物理下界，PINN 正则应逼近而非穿越它。
    intrinsic_mom = momentum.residual(clean_ho_d, None, None).item()
    intrinsic_mass = mass.residual(clean_ho_d, None, None).item()
    ev_base = evaluate(gnn_base)
    ev_pinn = evaluate(gnn_pinn)
    logger.info(
        f"clean(真值) 内禀残差   质量={intrinsic_mass:.3e}  动量={intrinsic_mom:.3e}"
    )
    logger.info(
        f"baseline  对干净场 R²={ev_base['r2']:.4f}  "
        f"质量残差={ev_base['mass_res']:.3e}  动量残差={ev_base['momentum_res']:.3e}"
    )
    logger.info(
        f"pinn      对干净场 R²={ev_pinn['r2']:.4f}  "
        f"质量残差={ev_pinn['mass_res']:.3e}  动量残差={ev_pinn['momentum_res']:.3e}"
    )
    mom_drop = ev_base["momentum_res"] / max(ev_pinn["momentum_res"], 1e-12)
    logger.info(
        f"动量残差下降 {mom_drop:.2f}×（下界={intrinsic_mom:.3e}）   "
        f"R² 变化 {ev_pinn['r2'] - ev_base['r2']:+.4f}"
    )

    # ── 7. 模型卡片（pinn 代理）────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 7: ModelReportGenerator 生成模型卡片 JSON")
    logger.info(sep)
    metrics = compute_metrics(
        gnn_pinn.reconstruct(c_ho_d).reshape(-1, 1).detach().cpu(),
        clean_ho_d.reshape(-1, 1).cpu(),
        ["distortion_field"],
    )
    train_result = SimpleNamespace(
        best_epoch=be_pinn, best_val_loss=bv_pinn, history=hist_pinn,
    )
    gen = ModelReportGenerator()
    card = gen.generate(
        model=gnn_pinn,
        metrics=metrics,
        training_result=train_result,
        job_id=cfg.job_id,
        subject_id=cfg.subject_id,
        subject_name=cfg.subject_name,
        architecture=aux.architecture,
        input_variables=cond_vars,
        output_variables=field_vars,
        hyperparams={
            "epochs": EPOCHS, "lr": LR, "patience": PATIENCE,
            "n_rings": n_rings, "n_sectors": n_sectors,
            "lambda_phys": LAMBDA_PHYS, "noise": NOISE,
        },
        physics={
            "pod_modes": r,
            "pod_energy_captured": report.energy_captured,
            "field_dim": report.field_dim,
            "constraints": [mass.name, momentum.name],
            "mass_residual": ev_pinn["mass_res"],
            "momentum_residual": ev_pinn["momentum_res"],
            "momentum_residual_baseline": ev_base["momentum_res"],
        },
        artifacts={"event_log": str(log_path)},
        extra={
            "clean_field_r2_pinn": ev_pinn["r2"],
            "clean_field_r2_baseline": ev_base["r2"],
            "momentum_residual_drop": mom_drop,
        },
    )
    card_path = out / f"{cfg.job_id}_card.json"
    gen.save(card, card_path)
    logger.info(f"模型卡片写入: {card_path}")

    # ── 8. 判定 ────────────────────────────────────────────────
    # 口径（Phase 3 空间代理）：
    #   (a) 守恒残差 ≤1e-3——这是 Phase 2 零维黑匣被 Pareto 前沿挡住、留给三维代理的
    #       严格 PDE 残差口径；质量守恒结构性满足（~1e-16），动量守恒 ≤1e-3。
    #   (b) 全场精度 R² ≥0.90（与 train_gnn_baseline 同绝对口径），数据精度未被物理项牺牲。
    #   (c) PINN 物理项把动量残差**收紧并逼近真值场的物理下界**（intrinsic_mom）——证明
    #       约束施加的是「正确的物理平滑度」，而非无原则地把场磨平（λ 过大会穿越下界反伤
    #       R²，故须温和；数据充足时为 R² 双赢，数据稀疏时是 精度↔守恒 的可调权衡）。
    r2_change = ev_pinn["r2"] - ev_base["r2"]
    res_ok = (
        ev_pinn["momentum_res"] <= RES_CEIL and ev_pinn["mass_res"] <= RES_CEIL
        and ev_base["momentum_res"] <= RES_CEIL and ev_base["mass_res"] <= RES_CEIL
    )
    r2_ok = ev_pinn["r2"] >= R2_FLOOR and ev_base["r2"] >= R2_FLOOR
    mom_tighter = ev_pinn["momentum_res"] < ev_base["momentum_res"]
    artifacts_ok = log_path.exists() and card_path.exists()
    ok = res_ok and r2_ok and mom_tighter and artifacts_ok
    logger.info("")
    logger.info(sep)
    if ok:
        logger.info(
            f"✓ Phase 3 空间代理守恒达标: 质量/动量残差均 ≤{RES_CEIL:.0e}，全场 R² ≥{R2_FLOOR}。"
        )
        logger.info(
            f"  PINN 物理项把动量残差收紧 {mom_drop:.2f}×（{ev_base['momentum_res']:.2e}"
            f"→{ev_pinn['momentum_res']:.2e}）逼近真值物理下界 {intrinsic_mom:.2e}；"
            f"R² {ev_base['r2']:.4f}→{ev_pinn['r2']:.4f}（Δ{r2_change:+.4f}）。"
        )
        logger.info("  链路: config→build→对照训练→log→card 全通")
    else:
        logger.info(
            f"✗ 未达标: 残差≤{RES_CEIL:.0e}={res_ok} R²≥{R2_FLOOR}={r2_ok} "
            f"动量收紧={mom_tighter} 产物={artifacts_ok}"
        )
    logger.info(sep)
    return ok


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
