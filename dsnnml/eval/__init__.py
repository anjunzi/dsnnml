# dsnnml/eval/__init__.py
"""评估机制族（方案 5.4.3 四级性能评估：基准/实例/集成/三方）。

  · BenchmarkRunner —— 按命名测试用例的指标阈值 + 通过规则出 pass/fail 报告（Custom-Aero-* 口径）。
  · 指标：r2 / rmse / mape / max_rel_error / f1 / auc（回归 + 分类/异常检测）。
"""

from .benchmark import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    CaseResult,
    MetricResult,
    MetricSpec,
    auc_score,
    f1_score,
    mape,
    max_rel_error,
    r2_score,
    rmse,
)

__all__ = [
    "BenchmarkRunner", "BenchmarkCase", "MetricSpec",
    "BenchmarkReport", "CaseResult", "MetricResult",
    "r2_score", "rmse", "mape", "max_rel_error", "f1_score", "auc_score",
]
