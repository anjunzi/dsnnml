# dsnnml/coupling/__init__.py
"""高低维耦合机制族（方案 6.3.1 高/低维融合数据传递）。

把降阶代理产出的界面量在传入下游前**校正到守恒**，并处理多速率时间对齐等耦合关切。
当前组件：
  · ConservationFilter —— 界面物理约束滤波（质量比例修正/能量加权拉平/单调性截断/残差重分配，表6-12）
  · AkimaTimeAligner —— 多速率时间对齐（Akima 样条 + 守恒量三级残差处理，6.3.1.3）
"""

__all__ = [
    "ConservationFilter", "ConservationFilterConfig", "FilterResult",
    "AkimaTimeAligner", "TimeAlignConfig", "AlignResult",
]


def __getattr__(name):
    """Keep numerical coupling tools usable without importing training dependencies."""
    if name in {"ConservationFilter", "ConservationFilterConfig", "FilterResult"}:
        from . import conservation_filter

        return getattr(conservation_filter, name)
    if name in {"AkimaTimeAligner", "TimeAlignConfig", "AlignResult"}:
        from . import time_alignment

        return getattr(time_alignment, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
