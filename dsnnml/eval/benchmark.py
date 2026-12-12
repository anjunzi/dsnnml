# dsnnml/eval/benchmark.py
"""四级评估跑分台 —— 指标阈值 + 通过规则（方案 5.4.3 表5-24/5-25）。

模型无关：调用方按用例提供 (y_pred, y_true)，runner 算指标、比阈值、按规则判通过，出报告。
通过规则覆盖方案口径：
  · all  —— 全部指标达标（实例测试集：误差<1%）；
  · any  —— 任一指标达标；
  · atleast(N) —— 至少 N 个指标达标（基准测试集：≥3 指标中 ≥2 满足）。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field
from typing import Callable

import torch

from dsnnml.training.metrics import relative_absolute_error, scalar_r2


# ── 指标 ────────────────────────────────────────────────────────
def r2_score(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    if y_true.ndim == 1:
        y_pred, y_true = y_pred.unsqueeze(-1), y_true.unsqueeze(-1)
    if y_true.ndim < 2 or y_pred.shape != y_true.shape or not y_true.numel():
        raise ValueError("R2 requires equal nonempty tensors with an output axis")
    width = y_true.shape[-1]
    p, t = y_pred.reshape(-1, width), y_true.reshape(-1, width)
    return sum(scalar_r2(p[:, i], t[:, i]) for i in range(width)) / width


def rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    return float((y_pred - y_true).pow(2).mean().sqrt())


def mape(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8) -> float:
    return float(relative_absolute_error(y_pred, y_true, eps).mean() * 100)


def max_rel_error(y_pred: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-8) -> float:
    return float(relative_absolute_error(y_pred, y_true, eps).max())


def f1_score(scores: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> float:
    pred = (scores > threshold).float().flatten()
    y = labels.float().flatten()
    tp = float((pred * y).sum())
    fp = float((pred * (1 - y)).sum())
    fn = float(((1 - pred) * y).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def auc_score(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """二分类 AUC（Mann-Whitney）。labels∈{0,1}。"""
    s = scores.flatten()
    y = labels.flatten()
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    wins = (pos.unsqueeze(1) > neg.unsqueeze(0)).float().sum()
    ties = (pos.unsqueeze(1) == neg.unsqueeze(0)).float().sum()
    return float((wins + 0.5 * ties) / (pos.numel() * neg.numel()))


# ── 规格 ────────────────────────────────────────────────────────
@dataclass
class MetricSpec:
    name: str
    fn: Callable[[torch.Tensor, torch.Tensor], float]
    threshold: float
    direction: str = "ge"                    # "ge"(≥) | "le"(≤)

    def evaluate(self, y_pred, y_true) -> MetricResult:
        val = self.fn(y_pred, y_true)
        ok = val >= self.threshold if self.direction == "ge" else val <= self.threshold
        return MetricResult(self.name, val, self.threshold, self.direction, ok)


@dataclass
class MetricResult:
    name: str
    value: float
    threshold: float
    direction: str
    passed: bool


@dataclass
class BenchmarkCase:
    name: str
    metrics: _typing.List[MetricSpec]
    pass_rule: str = "all"                   # "all" | "any" | "atleast"
    min_pass: int = 1                        # atleast 时生效


@dataclass
class CaseResult:
    name: str
    metric_results: _typing.List[MetricResult]
    passed: bool


@dataclass
class BenchmarkReport:
    cases: _typing.List[CaseResult]
    all_passed: bool = field(init=False)

    def __post_init__(self):
        self.all_passed = all(c.passed for c in self.cases)

    def format(self) -> str:
        lines = [f"[四级评估] {sum(c.passed for c in self.cases)}/{len(self.cases)} 用例通过"]
        for c in self.cases:
            lines.append(f"  {'PASS' if c.passed else 'FAIL'} {c.name}")
            for m in c.metric_results:
                op = "≥" if m.direction == "ge" else "≤"
                lines.append(f"      {m.name}={m.value:.4g} {op} {m.threshold}  "
                             f"{'✓' if m.passed else '✗'}")
        return "\n".join(lines)


class BenchmarkRunner:
    """跑分台：对一组用例评估模型输出，按规则判定通过。"""

    def __init__(self, cases: _typing.List[BenchmarkCase]):
        self.cases = cases

    def evaluate(self, predictions: _typing.Dict[str, _typing.Tuple[torch.Tensor, torch.Tensor]]) -> BenchmarkReport:
        """predictions: {case_name: (y_pred, y_true)}。缺用例视为该用例失败。"""
        results: _typing.List[CaseResult] = []
        for case in self.cases:
            if case.name not in predictions:
                results.append(CaseResult(case.name, [], False))
                continue
            y_pred, y_true = predictions[case.name]
            mrs = [m.evaluate(y_pred, y_true) for m in case.metrics]
            n_ok = sum(m.passed for m in mrs)
            if case.pass_rule == "all":
                passed = n_ok == len(mrs)
            elif case.pass_rule == "any":
                passed = n_ok >= 1
            elif case.pass_rule == "atleast":
                passed = n_ok >= case.min_pass
            else:
                raise ValueError(f"未知 pass_rule {case.pass_rule}")
            results.append(CaseResult(case.name, mrs, passed))
        return BenchmarkReport(cases=results)
