#!/usr/bin/env python3
# scripts/pipeline_smoke_test.py
"""
完整链路验证脚本

验证顺序：
  1. 构建 LSTMBlackbox（随机权重，相当于未训练）
  2. ONNX Export（step model + training model）
  3. ONNX Consistency Validation（PyTorch vs ONNX，200步）
  4. FMU Emulator（实例化 → 初始化 → 1000步）
  5. Latency Profile（p99 < 500µs）

全部通过 → 链路打通，可以进入真实训练。
任一失败 → 打印详细错误，对应阶段调试。

用法：
  python scripts/pipeline_smoke_test.py           # CPU
  python scripts/pipeline_smoke_test.py cuda      # GPU
"""

from __future__ import annotations

import logging
import random
import sys
import typing as _typing
from pathlib import Path

# 项目根目录加入路径（从任意目录运行均可）
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("smoke_test")


def run_smoke_test(
    output_dir: str = "/tmp/dsnnml_smoke_test",
    device: str = "cpu",
) -> bool:
    """
    Returns:
        True  — 全部通过，链路打通
        False — 有失败项
    """
    from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter
    from dsnnml.export.onnx_validator import ONNXConsistencyValidator
    from dsnnml.fmu.fmu_emulator import FMUEmulator, FMUEmulatorConfig
    from dsnnml.fmu.variable_spec import FMUVariableSpec
    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    from dsnnml.profiling.latency_profiler import LatencyProfiler

    results: _typing.Dict[str, bool] = {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ══════════════════════════════════════════════════════════
    # Step 1：构建模型（随机权重，用于验证链路而非精度）
    # ══════════════════════════════════════════════════════════
    sep = "=" * 60
    logger.info(sep)
    logger.info("Step 1: 构建 LSTMBlackbox")
    logger.info(sep)

    config = LSTMBlackboxConfig(
        input_dim=7,
        output_dim=3,
        input_variables=["N1", "N2", "Wf", "P3", "T3", "P_inlet", "T_inlet"],
        output_variables=["F", "SFC", "T4"],
        hidden_dims=[128, 128, 64],
        attention_heads=4,
        seq_len=200,
        dropout=0.1,
        # 占位归一化统计量（真实训练前从数据计算）
        input_mean=[8000.0, 12000.0, 1.2, 1.5e6, 750.0, 8e4, 260.0],
        input_std=[2000.0, 3000.0, 0.5, 5e5, 100.0, 2e4, 50.0],
        output_mean=[50000.0, 2.0e-5, 1400.0],
        output_std=[20000.0, 5.0e-6, 200.0],
    )

    model = LSTMBlackbox(config).eval()
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"参数量: {param_count:,}")
    results["model_build"] = True

    # ══════════════════════════════════════════════════════════
    # Step 2：ONNX Export
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 2: ONNX Export")
    logger.info(sep)

    step_model_path: _typing.Union[str, None] = None
    try:
        exporter = ONNXExporter(
            ONNXExportConfig(opset=18, simplify=True, export_training_model=True, device=device)
        )
        report = exporter.export(model, out / "onnx")
        step_model_path = report.step_model_path
        results["onnx_export"] = True
    except Exception as e:
        logger.error(f"ONNX Export 失败: {e}", exc_info=True)
        results["onnx_export"] = False
        return _print_summary(results)

    # ══════════════════════════════════════════════════════════
    # Step 3：数值一致性验证
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 3: ONNX Consistency Validation (200 步)")
    logger.info(sep)

    try:
        validator = ONNXConsistencyValidator(threshold=1e-4, atol=1e-5)
        c_report = validator.validate(
            pytorch_model=model,
            onnx_path=step_model_path,
            num_steps=200,
            device=device,
        )
        results["onnx_consistency"] = c_report.passed
    except Exception as e:
        logger.error(f"Consistency Validation 异常: {e}", exc_info=True)
        results["onnx_consistency"] = False

    # ══════════════════════════════════════════════════════════
    # Step 4 + 5：FMU Emulator + 延迟测试
    # ══════════════════════════════════════════════════════════
    logger.info("")
    logger.info(sep)
    logger.info("Step 4-5: FMU Emulator + Latency Profile (1000 步)")
    logger.info(sep)

    spec = FMUVariableSpec.blackbox_standard()
    fmu = FMUEmulator(
        FMUEmulatorConfig(
            onnx_step_model_path=step_model_path,
            variable_spec=spec,
            step_size_ms=1.0,
            device=device,
            enable_timing=True,
        )
    )

    try:
        fmu.instantiate()
        results["fmu_instantiate"] = True
    except Exception as e:
        logger.error(f"FMU instantiate 失败: {e}", exc_info=True)
        results["fmu_instantiate"] = False
        return _print_summary(results)

    def engine_inputs() -> _typing.Dict[str, float]:
        """模拟发动机稳态附近的传感器数据"""
        return {
            "N1":      random.gauss(8000, 500),
            "N2":      random.gauss(12000, 800),
            "Wf":      max(random.gauss(1.2, 0.1), 0.1),
            "P3":      random.gauss(1.5e6, 1e5),
            "T3":      random.gauss(750, 50),
            "P_inlet": random.gauss(8e4, 5e3),
            "T_inlet": random.gauss(260, 20),
        }

    try:
        profiler = LatencyProfiler(
            fmu=fmu,
            step_size_ms=1.0,
            warmup_steps=100,
            measure_steps=1000,
            target_ratio=0.5,  # p99 < 500µs
        )
        l_report = profiler.run(engine_inputs)
        results["fmu_latency"] = l_report.passed
    except Exception as e:
        logger.error(f"延迟测量异常: {e}", exc_info=True)
        results["fmu_latency"] = False
    finally:
        fmu.terminate()

    return _print_summary(results)


def _print_summary(results: _typing.Dict[str, bool]) -> bool:
    all_passed = all(results.values())
    sep = "=" * 60
    logger.info("")
    logger.info(sep)
    logger.info("Pipeline Smoke Test 汇总")
    logger.info(sep)

    checks = {
        "model_build":      "模型构建",
        "onnx_export":      "ONNX 导出",
        "onnx_consistency": "PyTorch / ONNX 数值一致性（联合容差 rtol=1e-4）",
        "fmu_instantiate":  "FMU 实例化",
        "fmu_latency":      "推理延迟 p99 < 500µs",
    }
    for key, label in checks.items():
        if key in results:
            icon = "✓" if results[key] else "✗"
            logger.info(f"  {icon}  {label}")
        else:
            logger.info(f"  -  {label}  (未执行)")

    logger.info("")
    if all_passed:
        logger.info("✓ 全部通过 — 链路打通，可以进入真实训练")
    else:
        failed = [checks.get(k, k) for k, v in results.items() if not v]
        logger.info(f"✗ 失败项: {failed}")
        logger.info("")
        logger.info("调试指引：")
        if not results.get("onnx_export", True):
            logger.info("  ONNX 导出失败 → 检查算子兼容性，尝试降低 opset 版本")
        if not results.get("onnx_consistency", True):
            logger.info("  数值不一致 → 检查 buffer 是否正确注册进 ONNX 图")
        if not results.get("fmu_latency", True):
            logger.info("  延迟超标 → 检查 ORT_ENABLE_ALL 是否生效，或减小 hidden_dims")
    logger.info(sep)

    return all_passed


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    success = run_smoke_test(device=dev)
    sys.exit(0 if success else 1)
