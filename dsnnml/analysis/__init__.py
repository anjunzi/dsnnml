# dsnnml/analysis/__init__.py
"""分析机制族（方案 6.6 敏感性分析与控制）。

  · sobol_indices —— 方差型全局敏感性（Saltelli）：一阶 Sᵢ + 全阶 S_Tᵢ，识别影响精度的关键输入。
  · morris_screening —— Morris 基本效应筛选（μ*/σ），低成本排序输入影响。
  · analyze_coverage —— 样本覆盖性分析（网格占据/边界覆盖/空窗报告，功能拆分 6.3）。
"""

from .coverage import CoverageReport, DimCoverage, analyze_coverage
from .sensitivity import (
    MorrisResult,
    SobolResult,
    morris_screening,
    sobol_indices,
)

__all__ = [
    "sobol_indices", "morris_screening", "SobolResult", "MorrisResult",
    "analyze_coverage", "CoverageReport", "DimCoverage",
]
