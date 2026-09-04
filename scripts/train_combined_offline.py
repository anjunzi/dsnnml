#!/usr/bin/env python3
# scripts/train_combined_offline.py
"""Phase 3：双模型合并轨离线演示（不起 HTTP，直跑 DefaultJobRunner）。

进气畸变科目（distortion.yaml）同时声明 model.primary（主黑匣 LSTM）+ model.auxiliary
（辅助 POD→GNN 拓扑代理），service 会自动走**合并轨**：两子模型一并训练、各产 ONNX、
顶层 events/card 聚合、`/model` 交付主黑匣 step 模型。

合并轨此前只有 `tests/service/test_service_e2e.py` 经 TestClient 端到端覆盖；调试时
起 FastAPI/TestClient 较重。本脚本**照搬 service 的执行路径**——手搭 `JobContext` 直接
调 `DefaultJobRunner`（与 `job_manager._run` 同款上下文），跑的是同一份代码，但无需 HTTP，
便于断点/打印/快速复现合并轨产物布局：

  job_dir/
    ├── events.jsonl          # 顶层合并事件流（每行带 model 标签）
    ├── card.json             # 顶层聚合卡片（models.primary / models.auxiliary）
    ├── onnx/blackbox_step.onnx   # 主黑匣 LSTM step 模型（/model 交付物）
    ├── primary/   {events.jsonl, card.json}
    └── auxiliary/ {events.jsonl, card.json, onnx/reconstruct.onnx}

主轨 Parquet 缺失时由 runner 自造合成连续轨迹；辅助轨自造合成 cond→畸变场。
overrides 压到最小规模仅验链路非精度（与 e2e 同口径）。

用法：
  .venv/Scripts/python.exe scripts/train_combined_offline.py
  .venv/Scripts/python.exe scripts/train_combined_offline.py cuda
"""

import json
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_combined_offline")

_ROOT = Path(__file__).parent.parent
_CONFIG = _ROOT / "configs" / "subjects" / "distortion.yaml"
_SHARED = _ROOT / "configs" / "shared_defaults.yaml"

# 最小规模 overrides（链路验证，非精度达标；与 e2e 同口径）
_OVERRIDES = {
    "epochs": 2,
    "seq_len": 16,
    "stride": 8,
    "batch_size": 32,
    "simplify": False,   # 跳过 onnxsim 提速
}


def run(device: str, job_dir: Path) -> dict:
    """手搭 JobContext 直跑 DefaultJobRunner（合并轨），返回顶层 summary。"""
    from dsnnml.service.runner import DefaultJobRunner, JobContext

    job_dir.mkdir(parents=True, exist_ok=True)
    ctx = JobContext(
        job_id="offline_combined",
        config_path=str(_CONFIG),
        shared_defaults_path=str(_SHARED),
        device=device,
        job_dir=job_dir,
        events_path=job_dir / "events.jsonl",
        card_path=job_dir / "card.json",
        model_path=job_dir / "onnx" / "blackbox_step.onnx",
        overrides=dict(_OVERRIDES),
    )

    logger.info("合并轨开跑（distortion.yaml）：主黑匣 LSTM + 辅助 POD→GNN，device=%s", device)
    summary = DefaultJobRunner()(ctx)

    # ── 校验顶层产物（与 e2e 断言同口径，离线复现） ──────────────
    logger.info("Step: 校验顶层产物布局")
    assert summary["track"] == "combined", summary
    assert summary["primary"]["track"] == "primary_blackbox"
    assert summary["auxiliary"]["track"] == "auxiliary_surrogate"
    assert summary["onnx_step_model"], "主黑匣 step 模型缺失"
    assert "r2" in summary and "auxiliary_r2" in summary

    # distortion.yaml 声明 pinn.enabled → 辅助轨叠加空间守恒物理项
    aux = summary["auxiliary"]
    assert aux["pinn_enabled"] is True, "辅助轨未启用 PINN"
    cons = aux["conservation_residual"]
    assert "mass_residual" in cons and "momentum_residual" in cons

    # 顶层 events：首行 run_start、末行 run_end，两模型都出现
    events = [
        json.loads(line)
        for line in ctx.events_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert events[0]["event"] == "run_start"
    assert events[-1]["event"] == "run_end"
    models_seen = {e.get("model") for e in events}
    assert {"primary", "auxiliary"} <= models_seen, models_seen

    # 顶层卡片聚合两份子卡片
    card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
    assert card["track"] == "combined"
    assert card["models"]["primary"]["architecture"] == "LSTMBlackbox"
    assert card["models"]["auxiliary"]["architecture"] == "GNNTopologyModel"

    # ONNX 交付物存在且合法
    import onnx

    step_onnx = Path(summary["onnx_step_model"])
    recon_onnx = job_dir / "auxiliary" / "onnx" / "reconstruct.onnx"
    assert step_onnx.is_file(), step_onnx
    assert recon_onnx.is_file(), recon_onnx
    onnx.checker.check_model(onnx.load(str(step_onnx)))
    onnx.checker.check_model(onnx.load(str(recon_onnx)))

    # ── 打印体检摘要 ─────────────────────────────────────────────
    logger.info("─" * 60)
    logger.info("✓ 合并轨离线演示通过")
    logger.info("  主轨 LSTM    : R²=%.4f  fmu_ready=%s  fmu_p99=%.1fµs",
                summary["r2"], summary["fmu_ready"],
                summary["fmu_p99_us"] or float("nan"))
    logger.info("  辅助 GNN 全场: R²=%.4f  p99=%.1fµs  pinn=%s",
                aux["r2"], (summary["auxiliary_p99_us"] or float("nan")),
                aux["pinn_enabled"])
    logger.info("  守恒残差     : mass=%.2e  momentum=%.2e",
                cons["mass_residual"], cons["momentum_residual"])
    logger.info("  交付 ONNX    : %s", step_onnx.name)
    logger.info("  辅助 ONNX    : %s", recon_onnx.relative_to(job_dir))
    logger.info("  events 行数  : %d（含 primary/auxiliary 两段）", len(events))
    logger.info("─" * 60)
    return summary


def main() -> int:
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    if not _CONFIG.is_file():
        logger.error("找不到配置: %s", _CONFIG)
        return 2
    with tempfile.TemporaryDirectory(prefix="combined_offline_") as td:
        run(device, Path(td) / "job")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
