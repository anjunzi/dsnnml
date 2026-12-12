#!/usr/bin/env python3
# scripts/pod_smoke_test.py
"""
POD 降维链路验证脚本（Phase 3 的「Phase-1 式」链路检收）。

POD 是高维空间场（如进气畸变场）的降维基座：离线 SVD 求正交基，在线 encode/decode
是纯 matmul。本脚本对 PODReducer 走通与 LSTM 链路同构的五步验证，证明它满足
FMU 实时预算（p99 < 500µs）并能 ONNX 导出、数值与 torch 一致。

验证顺序：
  1. 合成畸变场快照（周向 rake，物理动机的低秩谐波场 + 噪声）
  2. PODReducer.fit（按能量阈值自动选模态）→ 能量/压缩比报告
  3. 重建精度（相对 L2 误差）
  4. ONNX 导出 + onnxruntime 数值一致性（vs PyTorch）
  5. 在线路径延迟（单样本 encode+decode，p99 < 500µs）

全部通过 → POD 降维基座可用，可推进 POD→GNN 集成。

用法：
  python scripts/pod_smoke_test.py
"""

from __future__ import annotations

import logging
import sys
import time
import typing as _typing
from pathlib import Path

from dsnnml.export.torchscript import torchscript_export

# 项目根目录加入路径（从任意目录运行均可）
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pod_smoke_test")


def _synth_distortion_field(
    n_snapshots: int = 600,
    n_probes: int = 256,
    n_harmonics: int = 6,
    noise: float = 0.01,
    seed: int = 0,
):
    """
    合成一段进气畸变场快照矩阵 (N, D)。

    物理动机：周向畸变（ARP1420）以低阶圆周谐波为主。沿环形 rake 取 D 个探针角度，
    用前若干阶 cos/sin 谐波作空间模式，配时变系数 + 小噪声，得到真秩≈2·n_harmonics
    的高维场——正是 POD 能高效压缩的典型对象。
    """
    import torch

    g = torch.Generator().manual_seed(seed)
    theta = torch.linspace(0, 2 * torch.pi, n_probes)
    # 空间谐波基 (D, K)：[cos θ, sin θ, cos 2θ, sin 2θ, ...]
    cols = []
    for k in range(1, n_harmonics + 1):
        cols.append(torch.cos(k * theta))
        cols.append(torch.sin(k * theta))
    spatial = torch.stack(cols, dim=1)                       # (D, 2K)
    # 幅度按谐波阶递减（高阶畸变能量更低）
    amp = torch.tensor([1.0 / k for k in range(1, n_harmonics + 1)]).repeat_interleave(2)
    coeffs = torch.randn(n_snapshots, spatial.shape[1], generator=g) * amp
    base = torch.randn(n_probes, generator=g) * 0.2          # 稳态背景畸变
    field = base + coeffs @ spatial.t()
    if noise:
        field = field + torch.randn(n_snapshots, n_probes, generator=g) * noise
    return field


def run_pod_smoke_test(
    output_dir: str = "/tmp/dsnnml_pod_smoke",
    budget_us: float = 500.0,
) -> bool:
    """Returns True 全部通过；False 有失败项。"""
    import numpy as np
    import torch

    from dsnnml.models.reduction import PODReducer

    results: _typing.Dict[str, bool] = {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sep = "=" * 60

    # ══════════════════════════════════════════════════════════
    # Step 1：合成畸变场快照
    # ══════════════════════════════════════════════════════════
    logger.info(sep)
    logger.info("Step 1: 合成进气畸变场快照")
    logger.info(sep)
    n_probes = 256
    field = _synth_distortion_field(n_snapshots=600, n_probes=n_probes, n_harmonics=6)
    # 先切出一段保留集做诚实的重建/延迟评估（不参与 fit）
    train, holdout = field[:500], field[500:]
    logger.info(f"快照: {tuple(field.shape)}  (N=600 时刻 × D={n_probes} 探针)")
    results["synth"] = True

    # ══════════════════════════════════════════════════════════
    # Step 2：POD 拟合（能量阈值自动选模态）
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: PODReducer.fit（energy_threshold=0.999）")
    logger.info(sep)
    # 真秩≈12（6 阶 × cos/sin）+ 微噪：99.9% 能量阈值应保留全部信号模态。
    # 注：保留 e 比例能量 → 相对 L2 误差≈√(1−e)，故 99.9% 对应约 3% 误差。
    model, rep = PODReducer.fit(train, energy_threshold=0.999)
    model.eval()
    logger.info(
        f"D={rep.field_dim}  →  r={rep.n_modes} 模态  "
        f"(压缩比 {rep.compress_ratio:.3f}，能量 {rep.energy_captured*100:.3f}%)"
    )
    results["fit"] = 1 <= rep.n_modes <= rep.field_dim and rep.energy_captured >= 0.999

    # ══════════════════════════════════════════════════════════
    # Step 3：重建精度（保留集，未参与拟合）
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: 保留集重建精度（相对 L2）")
    logger.info(sep)
    with torch.no_grad():
        rel_err = model.reconstruction_error(holdout).item()
    logger.info(f"保留集相对重建误差: {rel_err:.4e}  (阈值 < 5e-2)")
    results["reconstruction"] = rel_err < 5e-2

    # ══════════════════════════════════════════════════════════
    # Step 4：ONNX 导出 + 数值一致性
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 4: ONNX 导出 + onnxruntime 一致性")
    logger.info(sep)
    onnx_path = out / "pod_reducer.onnx"
    sess = None
    try:
        import onnx
        import onnxruntime as ort

        x = holdout[:1].contiguous()                         # 单样本 (1, D)
        with torch.no_grad():
            y_torch = model(x)
        torchscript_export(
            model, (x,), str(onnx_path),
            input_names=["field"], output_names=["recon"],
            dynamic_axes={"field": {0: "batch"}, "recon": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(onnx_path)))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"field": x.numpy()})[0]
        max_diff = float(np.abs(y_torch.numpy() - y_onnx).max())
        logger.info(f"PyTorch vs ONNX MaxDiff: {max_diff:.2e}  (阈值 < 1e-5)")
        results["onnx_consistency"] = max_diff < 1e-5
    except ImportError as e:
        logger.warning(f"缺少 onnx/onnxruntime，跳过 ONNX 验证: {e}")
    except Exception as e:
        logger.error(f"ONNX 验证失败: {e}", exc_info=True)
        results["onnx_consistency"] = False

    # ══════════════════════════════════════════════════════════
    # Step 5：在线路径延迟（onnxruntime 单样本，p99 < budget）
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info(f"Step 5: 在线延迟（单样本 encode+decode，p99 < {budget_us:.0f}µs）")
    logger.info(sep)
    if sess is not None:
        feed = {"field": holdout[:1].numpy()}
        for _ in range(100):                                 # 预热
            sess.run(None, feed)
        samples_us = []
        for _ in range(2000):                                # 正式测量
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
    logger.info("POD Smoke Test 汇总")
    logger.info(sep)
    checks = {
        "synth":            "畸变场合成",
        "fit":              "POD 拟合（能量 ≥ 99%）",
        "reconstruction":   "保留集重建误差 < 5e-2",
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
        logger.info("✓ 全部通过 — POD 降维基座可用，可推进 POD→GNN 集成")
    else:
        failed = [checks.get(k, k) for k, v in results.items() if not v]
        logger.info(f"✗ 失败项: {failed}")
    logger.info(sep)
    return all_passed


if __name__ == "__main__":
    success = run_pod_smoke_test()
    sys.exit(0 if success else 1)
