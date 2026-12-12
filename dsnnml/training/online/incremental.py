# dsnnml/training/online/incremental.py
"""增量学习三级触发器 —— 精度持续修正的决策策略（方案 6.5.4 表6-24）。

黑匣长期运行随工况漂移精度下降。按误差/运行时长/新样本量决定采取哪级修正动作：

  触发条件                        动作(action)          周期        数据需求
  ────────────────────────────────────────────────────────────────────────
  单点误差 > 5%                   online_finetune       实时        1 个新样本
  平均误差 > 2%                   batch_update          每 100h     100+ 新样本
  误差趋势性上升                  full_retrain          每 500h     1000+ 新样本
  工况空间扩展                    expand(新增分支)      按需        500+ 扩展样本
  否则                            none                  —           —

本组件是**决策策略**（非模型）：`decide(...)` 综合当前指标出动作 + 触发原因，交编排层执行
（EWC 防遗忘见 `ewc.py`）。优先级：full_retrain > batch_update > online_finetune > expand > none。
"""

from __future__ import annotations

import math
import typing as _typing
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real


@dataclass
class IncrementalConfig:
    point_err_thresh: float = 0.05           # 单点误差阈值（5%）
    mean_err_thresh: float = 0.02            # 平均误差阈值（2%）
    batch_interval_h: float = 100.0          # 批量增量最小运行时长
    retrain_interval_h: float = 500.0        # 全量重训最小运行时长
    batch_min_samples: int = 100
    retrain_min_samples: int = 1000
    expand_min_samples: int = 500


@dataclass
class TriggerDecision:
    action: str                              # none|online_finetune|batch_update|full_retrain|expand
    reason: str


class IncrementalTrigger:
    """三级增量修正触发器（决策策略）。"""

    def __init__(self, config: _typing.Union[IncrementalConfig, None] = None):
        self.config = deepcopy(config) if config is not None else IncrementalConfig()
        self._validate_config()

    def _validate_config(self):
        if not isinstance(self.config, IncrementalConfig):
            raise ValueError("config must be IncrementalConfig")
        for name in ("point_err_thresh", "mean_err_thresh", "batch_interval_h", "retrain_interval_h"):
            _nonnegative(getattr(self.config, name), name)
        for name in ("batch_min_samples", "retrain_min_samples", "expand_min_samples"):
            value = getattr(self.config, name)
            if type(value) is not int or value < 1:
                raise ValueError(name + " must be a positive integer")

    def decide(
        self,
        *,
        point_error: float = 0.0,
        mean_error: float = 0.0,
        error_rising: bool = False,
        n_new_samples: int = 0,
        runtime_hours: float = 0.0,
        n_expansion_samples: int = 0,
    ) -> TriggerDecision:
        """综合指标决定修正动作（按优先级从重到轻短路）。"""
        self._validate_config()
        for name, value in (("point_error", point_error), ("mean_error", mean_error),
                            ("runtime_hours", runtime_hours)):
            _nonnegative(value, name)
        if type(error_rising) is not bool:
            raise ValueError("error_rising must be bool")
        for name, value in (("n_new_samples", n_new_samples), ("n_expansion_samples", n_expansion_samples)):
            if type(value) is not int or value < 0:
                raise ValueError(name + " must be a nonnegative integer")
        c = self.config
        # ① 误差趋势性上升 → 全量重训（最重）
        if (error_rising and runtime_hours >= c.retrain_interval_h
                and n_new_samples >= c.retrain_min_samples):
            return TriggerDecision("full_retrain",
                                   f"误差趋势上升 + 运行{runtime_hours:.0f}h≥{c.retrain_interval_h:.0f} "
                                   f"+ 新样本{n_new_samples}≥{c.retrain_min_samples}")
        # ② 平均误差超阈 → 批量增量
        if (mean_error > c.mean_err_thresh and runtime_hours >= c.batch_interval_h
                and n_new_samples >= c.batch_min_samples):
            return TriggerDecision("batch_update",
                                   f"平均误差 {mean_error:.3f}>{c.mean_err_thresh} + "
                                   f"运行{runtime_hours:.0f}h + 新样本{n_new_samples}")
        # ③ 单点误差超阈 → 在线单样本微调
        if point_error > c.point_err_thresh and n_new_samples >= 1:
            return TriggerDecision("online_finetune",
                                   f"单点误差 {point_error:.3f}>{c.point_err_thresh}")
        # ④ 工况空间扩展 → 新增分支
        if n_expansion_samples >= c.expand_min_samples:
            return TriggerDecision("expand",
                                   f"扩展工况样本 {n_expansion_samples}≥{c.expand_min_samples}")
        return TriggerDecision("none", "指标正常，无需修正")


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(name + " must be a finite nonnegative real number")
