# dsnnml/profiling/latency_profiler.py
"""
驱动 FMUEmulator 运行指定步数，统计 do_step() 延迟。
目标：p99 < step_size × 50%（1ms 步长下即 p99 < 500µs）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from dsnnml.fmu.fmu_emulator import FMUEmulator

logger = logging.getLogger(__name__)


@dataclass
class LatencyReport:
    step_size_ms: float
    budget_us: float
    target_ratio: float
    count: int
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    max_us: float
    passed: bool

    def summary(self) -> str:
        status = "✓ PASSED" if self.passed else "✗ FAILED"
        target_us = self.budget_us * self.target_ratio

        def bar(val: float, width: int = 20) -> str:
            ratio = min(val / self.budget_us, 1.0)
            filled = int(ratio * width)
            return f"[{'█' * filled}{'░' * (width - filled)}] {ratio * 100:.0f}%"

        lines = [
            f"Latency Profile  {status}",
            f"  budget:  {self.budget_us:.0f} µs  (step={self.step_size_ms} ms)",
            f"  target:  p99 < {target_us:.0f} µs  ({self.target_ratio*100:.0f}% of budget)",
            f"  {'─' * 45}",
            f"  mean:    {self.mean_us:7.1f} µs",
            f"  p50:     {self.p50_us:7.1f} µs",
            f"  p95:     {self.p95_us:7.1f} µs",
            f"  p99:     {self.p99_us:7.1f} µs  {bar(self.p99_us)}",
            f"  max:     {self.max_us:7.1f} µs  {bar(self.max_us)}",
            f"  count:   {self.count}",
        ]
        if not self.passed:
            lines.append(
                f"\n  ⚠ p99 超出目标 {target_us:.0f} µs，"
                f"建议检查 ORT 优化选项或减小 hidden_dims"
            )
        return "\n".join(lines)


class LatencyProfiler:
    """
    延迟测试器。

    流程：预热 warmup_steps 步（JIT 编译/缓存预热）→
          重置状态和计时 → 正式测量 measure_steps 步 → 输出报告。
    """

    def __init__(
        self,
        fmu: FMUEmulator,
        step_size_ms: float = 1.0,
        warmup_steps: int = 100,
        measure_steps: int = 1000,
        target_ratio: float = 0.5,
    ):
        self.fmu = fmu
        self.step_size_ms = step_size_ms
        self.warmup_steps = warmup_steps
        self.measure_steps = measure_steps
        self.target_ratio = target_ratio

    def run(self, input_generator=None) -> LatencyReport:
        """
        input_generator: 可调用对象，返回 dict[str, float]。
                         为 None 时使用随机值（仅测延迟）。
        """
        if input_generator is None:
            import random

            spec = self.fmu.config.variable_spec

            def input_generator():
                return {v.name: random.gauss(0, 1) for v in spec.inputs}

        step_s = self.step_size_ms / 1000.0

        # 预热
        logger.info(f"预热 {self.warmup_steps} 步...")
        self.fmu.enter_initialization_mode()
        self.fmu.exit_initialization_mode()
        for i in range(self.warmup_steps):
            self.fmu.set_inputs_batch(input_generator())
            self.fmu.do_step(i * step_s, step_s)

        # 重置
        self.fmu.enter_initialization_mode()
        self.fmu.exit_initialization_mode()
        self.fmu._step_times_us.clear()

        # 正式测量
        logger.info(f"正式测量 {self.measure_steps} 步...")
        for i in range(self.measure_steps):
            self.fmu.set_inputs_batch(input_generator())
            self.fmu.do_step(i * step_s, step_s)

        stats = self.fmu.get_timing_stats()
        budget_us = self.step_size_ms * 1000

        report = LatencyReport(
            step_size_ms=self.step_size_ms,
            budget_us=budget_us,
            target_ratio=self.target_ratio,
            count=int(stats["count"]),
            mean_us=stats["mean_us"],
            p50_us=stats["p50_us"],
            p95_us=stats["p95_us"],
            p99_us=stats["p99_us"],
            max_us=stats["max_us"],
            passed=stats["p99_us"] < budget_us * self.target_ratio,
        )
        logger.info("\n" + report.summary())
        return report
