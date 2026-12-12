#!/usr/bin/env python3
# scripts/gnn_smoke_test.py
"""
POD→GNN 拓扑代理链路验证（Phase 3 端到端检收）。

证明 GNNTopologyModel + PODReducer 的耦合链路可跑通且满足 FMU 实时预算：
全局条件（插板几何 + 畸变指数）→ GNN 在固定环面图上读出 POD 系数 → POD.decode
重建整个畸变场，且在线路径（同一张 ONNX 图）p99 < 500µs。

验证顺序：
  1. 合成「条件→畸变场」样本（插板在某周向角造 von-Mises 状畸变包 + 低阶谐波）
  2. PODReducer.fit（能量阈值选模态）→ 把全场标签压成 r 维系数
  3. 训练 GNN：cond → POD 系数（系数空间监督，CPU 数秒）
  4. 挂载 POD，保留集全场重建误差
  5. ONNX 导出 reconstruct 路径 + onnxruntime 一致性
  6. 在线延迟（单样本 cond→全场，p99 < 500µs）

用法：
  python scripts/gnn_smoke_test.py
"""

from __future__ import annotations

import logging
import sys
import time
import typing as _typing
from pathlib import Path

from dsnnml.export.torchscript import torchscript_export

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("gnn_smoke_test")


def run_gnn_smoke_test(
    output_dir: str = "/tmp/dsnnml_gnn_smoke",
    budget_us: float = 500.0,
) -> bool:
    import numpy as np
    import torch

    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducer
    from dsnnml.training.distortion_data import synth_cond_field

    results: _typing.Dict[str, bool] = {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60
    n_rings, n_sectors = 8, 24
    n_nodes = n_rings * n_sectors

    # ── Step 1：合成条件→畸变场样本 ───────────────────────────
    logger.info(sep)
    logger.info("Step 1: 合成「条件→畸变场」样本")
    logger.info(sep)
    conds, fields = synth_cond_field(1200, n_rings, n_sectors)
    c_tr, c_ho = conds[:1000], conds[1000:]
    f_tr, f_ho = fields[:1000], fields[1000:]
    logger.info(f"样本: cond {tuple(conds.shape)}  field {tuple(fields.shape)}  (D={n_nodes})")
    results["synth"] = True

    # ── Step 2：POD 把全场标签压成系数 ────────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: PODReducer.fit（energy_threshold=0.999）")
    logger.info(sep)
    reducer, rep = PODReducer.fit(f_tr, energy_threshold=0.999)
    reducer.eval()
    r = rep.n_modes
    logger.info(
        f"D={rep.field_dim} → r={r} 模态  "
        f"(压缩比 {rep.compress_ratio:.3f}，能量 {rep.energy_captured*100:.3f}%)"
    )
    coeff_tr = reducer.encode(f_tr).detach()             # (1000, r) 监督标签
    results["pod"] = rep.energy_captured >= 0.999

    # ── Step 3：训练 GNN（cond → POD 系数）────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 训练 GNN（cond → POD 系数，系数空间监督）")
    logger.info(sep)
    cfg = GNNTopologyConfig(
        n_rings=n_rings, n_sectors=n_sectors, cond_dim=4, pod_modes=r,
        hidden_dim=64, n_layers=3, dropout=0.0,
        input_variables=["baffle_x", "baffle_theta", "DPCP", "DPTOT"],
        output_variables=["distortion_field_reconstructed"],
    )
    model = GNNTopologyModel(cfg)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = torch.nn.MSELoss()
    first = None
    for epoch in range(300):
        opt.zero_grad()
        loss = loss_fn(model(c_tr), coeff_tr)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    logger.info(f"系数 MSE: {first:.4e} → {loss.item():.4e}  (降幅 {first/loss.item():.1f}×)")
    results["train"] = loss.item() < first * 0.2

    # ── Step 4：挂载 POD，保留集全场重建 ──────────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 4: 挂载 POD → 保留集全场重建（相对 L2）")
    logger.info(sep)
    model.attach_pod(reducer)
    model.eval()
    with torch.no_grad():
        recon = model.reconstruct(c_ho)
    num = torch.linalg.norm(f_ho - recon, dim=-1)
    den = torch.linalg.norm(f_ho - reducer.field_mean, dim=-1).clamp(min=1e-12)
    rel_err = (num / den).mean().item()
    logger.info(f"保留集相对重建误差: {rel_err:.4e}  (阈值 < 2e-1)")
    results["reconstruction"] = rel_err < 2e-1

    # ── Step 5：ONNX 导出 reconstruct + 一致性 ────────────────
    logger.info("")
    logger.info(sep)
    logger.info("Step 5: ONNX 导出 reconstruct 路径 + onnxruntime 一致性")
    logger.info(sep)
    onnx_path = out / "pod_gnn.onnx"
    sess = None

    class _ReconWrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, cond):
            return self.m.reconstruct(cond)

    try:
        import onnx
        import onnxruntime as ort

        wrap = _ReconWrap(model).eval()
        x = c_ho[:1].contiguous()
        with torch.no_grad():
            y_torch = wrap(x)
        torchscript_export(
            wrap, (x,), str(onnx_path),
            input_names=["cond"], output_names=["field"],
            dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"cond": x.numpy()})[0]
        max_diff = float(np.abs(y_torch.numpy() - y_onnx).max())
        logger.info(f"PyTorch vs ONNX MaxDiff: {max_diff:.2e}  (阈值 < 1e-5)")
        results["onnx_consistency"] = max_diff < 1e-5
    except ImportError as e:
        logger.warning(f"缺少 onnx/onnxruntime，跳过 ONNX 验证: {e}")
    except Exception as e:
        logger.error(f"ONNX 验证失败: {e}", exc_info=True)
        results["onnx_consistency"] = False

    # ── Step 6：在线延迟（cond→全场，p99 < budget）────────────
    logger.info("")
    logger.info(sep)
    logger.info(f"Step 6: 在线延迟（单样本 cond→全场，p99 < {budget_us:.0f}µs）")
    logger.info(sep)
    if sess is not None:
        feed = {"cond": c_ho[:1].numpy()}
        for _ in range(100):
            sess.run(None, feed)
        samples_us = []
        for _ in range(2000):
            t0 = time.perf_counter()
            sess.run(None, feed)
            samples_us.append((time.perf_counter() - t0) * 1e6)
        arr = np.array(samples_us)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        logger.info(
            f"mean={arr.mean():.1f}µs  p50={p50:.1f}µs  p95={p95:.1f}µs  "
            f"p99={p99:.1f}µs  max={arr.max():.1f}µs"
        )
        results["latency"] = p99 < budget_us
    else:
        logger.warning("无 onnxruntime 会话，跳过延迟测量")

    return _print_summary(results)


def _print_summary(results: _typing.Dict[str, bool]) -> bool:
    all_passed = all(results.values())
    sep = "=" * 60
    logger.info("")
    logger.info(sep)
    logger.info("POD→GNN Smoke Test 汇总")
    logger.info(sep)
    checks = {
        "synth":            "条件→畸变场合成",
        "pod":              "POD 拟合（能量 ≥ 99.9%）",
        "train":            "GNN 训练（系数 MSE 显著下降）",
        "reconstruction":   "保留集全场重建误差 < 2e-1",
        "onnx_consistency": "PyTorch / ONNX 一致性 < 1e-5",
        "latency":          "在线 p99 < 500µs",
    }
    for key, label in checks.items():
        if key in results:
            icon = "✓" if results[key] else "✗"
            logger.info(f"  {icon}  {label}")
        else:
            logger.info(f"  -  {label}  (未执行)")
    logger.info("")
    if all_passed:
        logger.info("✓ 全部通过 — POD→GNN 拓扑代理链路可用，满足 FMU 实时预算")
    else:
        failed = [checks.get(k, k) for k, v in results.items() if not v]
        logger.info(f"✗ 失败项: {failed}")
    logger.info(sep)
    return all_passed


if __name__ == "__main__":
    success = run_gnn_smoke_test()
    sys.exit(0 if success else 1)
