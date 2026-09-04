#!/usr/bin/env python3
# scripts/train_gnn_baseline.py
"""
Phase 3 里程碑：POD→GNN 进气畸变拓扑代理训练（独立训练脚本）。

定位：与 train_pinn_baseline.py 平级的「单模型训练驱动」，但训练对象是辅助
模型 GNNTopologyModel（而非主黑匣 LSTM）。打通「后端给 distortion.yaml →
DSNNML 拟合 POD + 训练 GNN → 回传日志 + 模型卡片」链路，产物契约与对外接口
三件套一致（events.jsonl / card.json），便于后续直接接入 service 控制面。

口径说明：
  · 全场标签先由 PODReducer 压成 r 个系数（r≪D），GNN 在**系数空间**监督训练；
    挂载 POD 后 reconstruct = decode(forward) 在同一张图里还原全场。
  · 评估在全场上做：保留集相对 L2 重建误差 + 全场 R²。重建误差 = POD 截断误差
    （下界 √(1−energy)）⊕ GNN 系数预测误差，故达标口径定为
    **全场 R² ≥ 0.90 且相对 L2 < 0.20**（链路 + 代理精度验证，非真实数据验收）。
  · 真实畸变 Parquet 接入前，本脚本自造「条件→畸变场」合成数据（插板周向
    von-Mises 畸变包 + 低阶谐波 + 径向梯度），低秩光滑、可被 POD/GNN 学习。

流程：
  1. ConfigParser.parse(distortion.yaml)          → TrainingConfig
  2. 合成 cond→field 样本，先切分（train/val/holdout）再拟合（防泄露）
  3. builder.build_distortion_surrogate            → 拟合 POD + 构建对齐的 GNN + 挂载
  4. reducer.encode(fields) 把全场标签压成系数（系数空间监督）
  5. 训练 GNN（cond→系数），val 早停；TrainingLogger 写 JSONL 事件流
  6. 保留集全场重建评估 → ModelReportGenerator 写模型卡片 JSON

用法：
  .venv/Scripts/python.exe scripts/train_gnn_baseline.py
  .venv/Scripts/python.exe scripts/train_gnn_baseline.py cuda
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
logger = logging.getLogger("train_gnn")

R2_FLOOR = 0.90           # 保留集全场 R² 达标线
REL_L2_CEIL = 0.20        # 保留集相对 L2 重建误差上限
ENERGY_THRESHOLD = 0.99   # POD 模态选取的累计能量阈值
EPOCHS = 400
PATIENCE = 40


def run(device: str = "cpu", output_dir: str | None = None) -> bool:
    import torch

    from dsnnml.tools.config_parser import ConfigParser
    from dsnnml.training.builder import build_distortion_surrogate
    from dsnnml.training.distortion_data import synth_cond_field
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.report import ModelReportGenerator

    root = Path(__file__).parent.parent
    out = Path(output_dir or Path(tempfile.gettempdir()) / "dsnnml_train_gnn")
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
    for w in result.warnings:
        logger.warning(f"配置告警: {w}")
    cfg = result.config
    cfg.job_id = cfg.job_id or "demo-gnn-0001"
    aux = cfg.model.auxiliary
    cond_vars = [v.name for v in aux.input_spec.variables]
    field_vars = [v.name for v in aux.output_spec.variables]
    n_rings = int((aux.config or {}).get("n_rings", 8))
    n_sectors = int((aux.config or {}).get("n_sectors", 24))
    logger.info(
        f"subject={cfg.subject_id} 辅助架构={aux.architecture} "
        f"拓扑={n_rings}×{n_sectors}(N={n_rings*n_sectors}) cond={cond_vars}"
    )

    # ── 2. 合成数据：先切分再拟合（防泄露）─────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: 合成 cond→field 样本（先切分再拟合 POD）")
    logger.info(sep)
    conds, fields = synth_cond_field(1400, n_rings, n_sectors)
    n_tr, n_val = 1000, 200
    c_tr, f_tr = conds[:n_tr], fields[:n_tr]
    c_val, f_val = conds[n_tr:n_tr + n_val], fields[n_tr:n_tr + n_val]
    c_ho, f_ho = conds[n_tr + n_val:], fields[n_tr + n_val:]
    logger.info(
        f"样本: train={n_tr} val={n_val} holdout={c_ho.shape[0]}  "
        f"D={fields.shape[1]}"
    )

    # ── 3. 装配畸变代理：POD(train) + 对齐 GNN + 挂载 ──────────
    logger.info("")
    logger.info(sep)
    logger.info(f"Step 3: build_distortion_surrogate（POD energy≥{ENERGY_THRESHOLD}）")
    logger.info(sep)
    gnn, reducer, report = build_distortion_surrogate(
        cfg, f_tr, energy_threshold=ENERGY_THRESHOLD
    )
    gnn = gnn.to(device)
    reducer = reducer.to(device)
    r = report.n_modes
    logger.info(
        f"POD: D={report.field_dim} → r={r} 模态  "
        f"压缩比={report.compress_ratio:.3f}  能量={report.energy_captured*100:.3f}%"
    )
    logger.info(f"GNN 参数量: {sum(p.numel() for p in gnn.parameters()):,}")

    # ── 4. 系数空间标签 ────────────────────────────────────────
    c_tr_d, f_tr_d = c_tr.to(device), f_tr.to(device)
    c_val_d, f_val_d = c_val.to(device), f_val.to(device)
    with torch.no_grad():
        coeff_tr = reducer.encode(f_tr_d).detach()
        coeff_val = reducer.encode(f_val_d).detach()

    # ── 5. 训练 GNN（cond→系数，val 早停 + JSONL 事件流）───────
    logger.info("")
    logger.info(sep)
    logger.info("Step 5: 训练 GNN（系数空间监督）+ TrainingLogger")
    logger.info(sep)
    opt = torch.optim.Adam(gnn.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = torch.nn.MSELoss()

    log_path = out / f"{cfg.job_id}.jsonl"
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history: list[dict] = []

    def field_r2(model) -> float:
        """val 集全场 R²（reconstruct → 与真场比）。"""
        model.eval()
        with torch.no_grad():
            recon = model.reconstruct(c_val_d)
        m = compute_metrics(
            recon.reshape(-1, 1).cpu(), f_val_d.reshape(-1, 1).cpu(),
            ["distortion_field"],
        )
        return m.r2

    with TrainingLogger(log_path, job_id=cfg.job_id,
                        subject_id=cfg.subject_id) as event_log:
        event_log.run_start(
            epochs=EPOCHS, lr=5e-3, device=device,
            num_params=sum(p.numel() for p in gnn.parameters()),
            output_variables=field_vars,
            model="GNNTopologyModel", pod_modes=r,
            pod_energy=report.energy_captured,
        )
        first_loss = None
        for epoch in range(1, EPOCHS + 1):
            gnn.train()
            opt.zero_grad()
            loss = loss_fn(gnn(c_tr_d), coeff_tr)
            loss.backward()
            opt.step()
            sched.step()
            if first_loss is None:
                first_loss = loss.item()

            gnn.eval()
            with torch.no_grad():
                val_loss = loss_fn(gnn(c_val_d), coeff_val).item()
            rec = {
                "epoch": epoch,
                "train_loss": loss.item(),
                "val_loss": val_loss,
                "val_r2": field_r2(gnn),
                "lr": opt.param_groups[0]["lr"],
            }
            history.append(rec)
            event_log.epoch(rec)

            if val_loss < best_val - 1e-9:
                best_val, best_epoch = val_loss, epoch
                best_state = {k: v.detach().clone()
                              for k, v in gnn.state_dict().items()}
            if epoch % 40 == 0 or epoch == 1:
                logger.info(
                    f"epoch {epoch:>3}  train={loss.item():.4e}  "
                    f"val={val_loss:.4e}  val_R²={rec['val_r2']:.4f}"
                )
            if epoch - best_epoch >= PATIENCE:
                logger.info(f"早停于 epoch {epoch}（best={best_epoch}）")
                break

        if best_state is not None:
            gnn.load_state_dict(best_state)
        stopped_early = (epoch < EPOCHS)
        event_log.run_end(
            best_epoch=best_epoch, best_val_loss=best_val,
            stopped_early=stopped_early,
        )
    coeff_drop = first_loss / max(loss.item(), 1e-12)
    logger.info(
        f"系数 MSE: {first_loss:.4e} → {loss.item():.4e}（{coeff_drop:.1f}× 改善）"
    )
    logger.info(f"训练事件流写入: {log_path}")

    # ── 6. 保留集全场重建评估 ──────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 6: 保留集全场重建评估")
    logger.info(sep)
    c_ho_d, f_ho_d = c_ho.to(device), f_ho.to(device)
    gnn.eval()
    with torch.no_grad():
        recon_ho = gnn.reconstruct(c_ho_d)
    num = torch.linalg.norm(f_ho_d - recon_ho, dim=-1)
    den = torch.linalg.norm(f_ho_d - reducer.field_mean, dim=-1).clamp(min=1e-12)
    rel_l2 = (num / den).mean().item()
    metrics = compute_metrics(
        recon_ho.reshape(-1, 1).cpu(), f_ho_d.reshape(-1, 1).cpu(),
        ["distortion_field"],
    )
    logger.info(
        f"全场 R²={metrics.r2:.4f}  RMSE={metrics.rmse:.4g}  "
        f"相对L2={rel_l2:.4f}"
    )

    # ── 7. 模型卡片 ────────────────────────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 7: ModelReportGenerator 生成模型卡片 JSON")
    logger.info(sep)
    train_result = SimpleNamespace(
        best_epoch=best_epoch, best_val_loss=best_val, history=history,
    )
    gen = ModelReportGenerator()
    card = gen.generate(
        model=gnn,
        metrics=metrics,
        training_result=train_result,
        job_id=cfg.job_id,
        subject_id=cfg.subject_id,
        subject_name=cfg.subject_name,
        architecture=aux.architecture,
        input_variables=cond_vars,
        output_variables=field_vars,
        hyperparams={
            "epochs": EPOCHS, "lr": 5e-3, "patience": PATIENCE,
            "n_rings": n_rings, "n_sectors": n_sectors,
            "hidden_dim": gnn.config.hidden_dim, "n_layers": gnn.config.n_layers,
        },
        physics={
            "pod_modes": r,
            "pod_energy_captured": report.energy_captured,
            "pod_compress_ratio": report.compress_ratio,
            "field_dim": report.field_dim,
        },
        artifacts={"event_log": str(log_path)},
        extra={
            "holdout_field_r2": metrics.r2,
            "holdout_relative_l2": rel_l2,
            "coeff_mse_reduction": coeff_drop,
        },
    )
    card_path = out / f"{cfg.job_id}_card.json"
    gen.save(card, card_path)
    logger.info(f"模型卡片写入: {card_path}")

    # ── 8. 判定 ────────────────────────────────────────────────
    r2_ok = metrics.r2 >= R2_FLOOR
    l2_ok = rel_l2 <= REL_L2_CEIL
    artifacts_ok = log_path.exists() and card_path.exists()
    ok = r2_ok and l2_ok and artifacts_ok
    logger.info("")
    logger.info(sep)
    if ok:
        logger.info(
            f"✓ POD→GNN 畸变代理训练达标: 全场 R²={metrics.r2:.4f} ≥ {R2_FLOOR}，"
            f"相对L2={rel_l2:.4f} ≤ {REL_L2_CEIL}"
        )
        logger.info("  链路: config→build→train→log→card 全通（产物契约同对外三件套）")
    else:
        logger.info(
            f"✗ 未达标: R²达标={r2_ok}（{metrics.r2:.4f}） "
            f"L2达标={l2_ok}（{rel_l2:.4f}） 产物={artifacts_ok}"
        )
    logger.info(sep)
    return ok


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sys.exit(0 if run(device=dev) else 1)
