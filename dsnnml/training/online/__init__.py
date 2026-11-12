# dsnnml/training/online/__init__.py
"""在线/增量学习机制族（方案 6.5.4 神经网络精度持续修正）。

  · EWC —— 批次损失梯度平方均值加权惩罚；旨在减轻遗忘，不是逐样本 Fisher 或效果保证。
  · IncrementalTrigger —— 增量学习三级触发器（单样本/小批量/全量重训决策，6.5.4）。
后续：多源数据平滑切换（6.5.5）入此子包。
"""

from .ewc import EWC, EWCState
from .incremental import IncrementalConfig, IncrementalTrigger, TriggerDecision

__all__ = ["EWC", "EWCState", "IncrementalTrigger", "IncrementalConfig", "TriggerDecision"]
