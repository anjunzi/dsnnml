#!/usr/bin/env python3
# scripts/field_surrogate_smoke_test.py
"""Phase 3.5：三维降维时序代理（POD+LSTM+RBF）端到端链路验证（合成数据）。

方案 5.1 两大目标之一的骨架检收：合成「边界条件时序 → 演化粗网格场」数据 →
assemble（fit POD + fit RBF + 搭 LSTM）→ 系数空间训练 LSTM → 保留集全链重建（cond→稠密面矩阵）
→ ONNX 导出对齐 → 在线 step 延迟。精度为链路验证口径（非真实 CFD 达标）。

用法：.venv/Scripts/python.exe scripts/field_surrogate_smoke_test.py
"""
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dsnnml.export.torchscript import torchscript_export

sys.path.insert(0, str(Path(__file__).parent.parent))

from dsnnml.models.field_surrogate import FieldSurrogate, FieldSurrogateStepWrapper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("field_surrogate_smoke")


def _grid(n):
    xs = torch.linspace(0, 1, n)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)


def _synth(coarse_coords, dense_coords, n_traj=40, T=40, cond_dim=3, k=5, seed=0):
    """合成：cond 时序驱动 k 个空间模态的一阶滞后演化 → 粗/稠密网格场时序。"""
    g = torch.Generator().manual_seed(seed)
    Dc = coarse_coords.shape[0]
    # 空间模态（粗、稠密各一套，但共享模态幅值轨迹，模拟同一物理场两种分辨率）
    basis_c, _ = torch.linalg.qr(torch.randn(Dc, k, generator=g))
    # cond → 模态目标幅值的线性映射；一阶滞后让幅值有时序惯性
    W = torch.randn(cond_dim, k, generator=g)
    conds, fields_c = [], []
    for _ in range(n_traj):
        cond = torch.randn(T, cond_dim, generator=g) * 0.5
        cond = torch.cumsum(cond, dim=0) / (torch.arange(T).float()[:, None] + 1).sqrt()
        amp_target = cond @ W
        amp = torch.zeros(T, k)
        a = torch.zeros(k)
        for t in range(T):
            a = 0.7 * a + 0.3 * amp_target[t]      # 一阶滞后（热惯性）
            amp[t] = a
        conds.append(cond)
        fields_c.append(amp @ basis_c.t())          # (T, Dc)
    return torch.stack(conds), torch.stack(fields_c)  # (n,T,cond), (n,T,Dc)


def main() -> int:
    torch.manual_seed(0)
    coarse = _grid(6)        # 36 粗网格单元
    dense = _grid(16)        # 256 稠密面矩阵节点
    cond_dim = 3

    cond, field_c = _synth(coarse, dense, n_traj=48, T=40, cond_dim=cond_dim)
    # 先切分再用训练段拟合 POD/RBF（防泄露）
    n_tr = 36
    snaps_tr = field_c[:n_tr].reshape(-1, coarse.shape[0])   # (n_tr*T, Dc)

    logger.info("assemble：fit POD + fit RBF + 搭 LSTM")
    model, rep = FieldSurrogate.assemble(
        snaps_tr, coarse, dense, cond_dim=cond_dim,
        energy_threshold=0.999, hidden_dims=[64, 64], seq_len=40,
    )
    logger.info("  POD 模态 r=%d（能量 %.3f）｜RBF 源%d→目标%d（LOOCV %.2e）",
                rep.pod_modes, rep.pod_energy_captured, rep.coarse_dim, rep.dense_dim,
                rep.rbf_loocv_error)

    # ── 系数空间训练 LSTM ──────────────────────────────────────
    cond_tr, fc_tr = cond[:n_tr], field_c[:n_tr]
    target_tr = model.encode_field(fc_tr)                    # (n_tr,T,r)
    opt = torch.optim.Adam(model.lstm.parameters(), lr=5e-3)
    model.train()
    for ep in range(400):
        opt.zero_grad()
        pred = model(cond_tr)
        loss = torch.nn.functional.mse_loss(pred, target_tr)
        loss.backward()
        opt.step()
        if ep % 100 == 0 or ep == 399:
            logger.info("  ep %4d  coeff_mse=%.4e", ep, loss.item())

    # ── 保留集全链重建（cond → 稠密面矩阵）────────────────────
    model.eval()
    cond_te, fc_te = cond[n_tr:], field_c[n_tr:]
    # 稠密真值：用 RBF 把保留集粗场升维（同一升维算子，作为骨架口径的参照）
    with torch.no_grad():
        dense_true = model.rbf.lift(fc_te)                   # (n_te,T,D_dense)
        dense_pred = model.reconstruct(cond_te)              # 全链
        ss_res = (dense_pred - dense_true).pow(2).sum()
        ss_tot = (dense_true - dense_true.mean()).pow(2).sum()
        r2 = 1 - (ss_res / ss_tot).item()
        rel_l2 = (dense_pred - dense_true).norm() / dense_true.norm()
    logger.info("保留集全链重建：稠密面矩阵 R²=%.4f  相对L2=%.4f", r2, rel_l2.item())

    # ── ONNX 导出对齐 ─────────────────────────────────────────
    class _Recon(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, c):
            return self.m.reconstruct(c)

    onnx_path = Path(__file__).parent / "_field_surrogate.onnx"
    recon = _Recon(model).eval()
    with torch.no_grad():
        torchscript_export(recon, (cond_te[:1],), str(onnx_path),
                          input_names=["cond"], output_names=["field"],
                          dynamic_axes={"cond": {0: "b", 1: "t"}, "field": {0: "b", 1: "t"}},
                          opset_version=18, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"cond": cond_te.numpy()})[0]
    with torch.no_grad():
        ref = model.reconstruct(cond_te).numpy()
    maxdiff = float(np.abs(got - ref).max())
    logger.info("ONNX vs torch MaxDiff=%.2e", maxdiff)

    # ── FMU 路径 step 延迟（有状态 step-ONNX，h/c 显式回灌）────────
    wrapper = FieldSurrogateStepWrapper(model).eval()
    step_path = Path(__file__).parent / "_field_step.onnx"
    dummies = wrapper.dummy_inputs()
    with torch.no_grad():
        torchscript_export(wrapper, dummies, str(step_path),
                          input_names=wrapper.input_names(),
                          output_names=wrapper.output_names(),
                          opset_version=18, dynamo=False)
    step_sess = ort.InferenceSession(str(step_path), providers=["CPUExecutionProvider"])
    in_names = wrapper.input_names()
    # 初始 h/c 零状态
    hc = {n: d.numpy() for n, d in zip(in_names[1:], dummies[1:])}
    x1 = np.random.randn(1, cond_dim).astype("float32")
    for _ in range(50):                         # 预热 + 状态回灌
        outs = step_sess.run(None, {in_names[0]: x1, **hc})
        hc = {in_names[1 + i]: outs[1 + i] for i in range(len(in_names) - 1)}
    step_ts = []
    for _ in range(1000):
        t0 = time.perf_counter()
        outs = step_sess.run(None, {in_names[0]: x1, **hc})
        step_ts.append((time.perf_counter() - t0) * 1e6)
        hc = {in_names[1 + i]: outs[1 + i] for i in range(len(in_names) - 1)}
    step_p99 = float(np.percentile(step_ts, 99))
    logger.info("FMU 路径 step-ONNX：p50=%.1f p99=%.1fµs（< 500µs ? %s）",
                float(np.percentile(step_ts, 50)), step_p99,
                "✓" if step_p99 < 500 else "✗")

    onnx_path.unlink(missing_ok=True)
    step_path.unlink(missing_ok=True)
    ok = r2 >= 0.90 and maxdiff < 1e-3 and step_p99 < 500
    logger.info("─" * 56)
    logger.info("判定：%s（骨架口径 R²≥0.90 + ONNX 对齐 + FMU step p99<500µs）",
                "PASS ✅" if ok else "未达标")
    logger.info("─" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
