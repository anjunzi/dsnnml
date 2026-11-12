# dsnnml/models/reduction/__init__.py
"""降阶 / 升维机制族（Model Reduction & Lifting）。

把高维场与低维表示互相转换的机制组件集中于此，统一「离线 fit → 在线 matmul」契约：

  组件                       输入            产出接口             角色（方案 6.3.3）
  ───────────────────────────────────────────────────────────────────────────────
  PODReducer                 场快照          encode / decode      空间降维（主要方法，数据驱动）
  DMDReducer                 时序快照        predict / reconstruct 动态模态分解（补充，数据驱动）
  RBFLifter                  源/目标坐标     lift                 升维回稠密网格
  ── 状态空间族（模型驱动，输入全阶 LTI (A,B,C,D)）──
  StateSpaceModel            A,B,C,D         transfer_function/h2_norm  LTI 载体 + 误差度量
  KrylovReducer.reduce       LTI + 阶数      降阶 LTI             Arnoldi 矩匹配（辅助，H2≤5%）
  BalancedTruncationReducer  LTI + 阶数      降阶 LTI + Hankel σ  Gramian 平衡截断（校核，H∞ 界）

共性：数据驱动者 `@classmethod fit(...)`、模型驱动者 `@classmethod reduce(ssm, order)`，均返回
`(component, report)`。在线路径纯 matmul、ONNX 友好（DMD/状态空间族为离线分析，内部复数/float64）。
能量选秩共享 `_common.resolve_rank_by_energy`。
"""

from .balanced_truncation import BalancedTruncationReducer, BTFitReport
from .dmd import DMDConfig, DMDFitReport, DMDReducer
from .krylov import KrylovFitReport, KrylovReducer
from .pod import PODFitReport, PODReducer, PODReducerConfig
from .pod_identification import identify_pod_dynamics
from .pod_projection import project_pod_lti
from .rbf import RBFFitReport, RBFLifter, RBFLifterConfig
from .state_space import StateSpaceConfig, StateSpaceModel, h2_relative_error

__all__ = [
    "PODReducer", "PODReducerConfig", "PODFitReport",
    "project_pod_lti",
    "identify_pod_dynamics",
    "DMDReducer", "DMDConfig", "DMDFitReport",
    "RBFLifter", "RBFLifterConfig", "RBFFitReport",
    "StateSpaceModel", "StateSpaceConfig", "h2_relative_error",
    "KrylovReducer", "KrylovFitReport",
    "BalancedTruncationReducer", "BTFitReport",
]
