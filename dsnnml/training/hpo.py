# dsnnml/training/hpo.py
"""超参数搜索 —— 自动搜索 + 多目标帕累托前沿（方案 5.3.1.3 / 5.3.7.2）。

对训练超参（学习率/隐藏层/层数/权重等）做自动搜索，支持单目标与**多目标帕累托**
（如同时优化 精度↑ 与 延迟↓）。引擎自包含（随机搜索 + 帕累托提取，无外部依赖），
若环境装有 **Optuna** 可切 TPE 采样器（`sampler="optuna"`）。

搜索空间声明（dict）：
    {"lr": ("float", 1e-4, 1e-2, {"log": True}),
     "hidden": ("int", 32, 256),
     "n_layers": ("categorical", [1, 2, 3])}
目标函数 `objective(params: dict) -> float | tuple[float,...]`；directions 指定各目标 min/max。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Trial:
    params: dict
    values: tuple[float, ...]


@dataclass
class HPOResult:
    trials: list[Trial]
    directions: list[str]
    best_params: dict | None = None          # 单目标最优
    best_value: float | None = None
    pareto_front: list[Trial] = field(default_factory=list)  # 多目标非支配解

    def format(self) -> str:
        if len(self.directions) == 1:
            return f"[HPO 单目标 {self.directions[0]}] best={self.best_value:.4g}  params={self.best_params}"
        lines = [f"[HPO 多目标 {self.directions}] 帕累托前沿 {len(self.pareto_front)} 个解："]
        for t in self.pareto_front:
            lines.append(f"  values={tuple(round(v, 4) for v in t.values)}  params={t.params}")
        return "\n".join(lines)


def _suggest(spec, rng: np.random.Generator):
    kind = spec[0]
    if kind == "float":
        lo, hi = spec[1], spec[2]
        opts = spec[3] if len(spec) > 3 else {}
        if opts.get("log"):
            return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        return float(rng.uniform(lo, hi))
    if kind == "int":
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "categorical":
        choices = spec[1]
        return choices[int(rng.integers(0, len(choices)))]
    raise ValueError(f"未知超参类型 {kind}")


def _dominates(a: tuple, b: tuple, directions: list[str]) -> bool:
    """a 支配 b：所有目标不差、至少一个严格更优（按 direction 定向）。"""
    better_any = False
    for av, bv, d in zip(a, b, directions):
        # 统一成「越小越好」
        ai, bi = (av, bv) if d == "minimize" else (-av, -bv)
        if ai > bi:
            return False
        if ai < bi:
            better_any = True
    return better_any


def _pareto_front(trials: list[Trial], directions: list[str]) -> list[Trial]:
    front = []
    for t in trials:
        if not any(_dominates(o.values, t.values, directions) for o in trials if o is not t):
            front.append(t)
    return front


def optimize(
    objective: Callable[[dict], float | tuple],
    search_space: dict,
    *,
    n_trials: int = 50,
    directions: list[str] | None = None,
    sampler: str = "random",
    seed: int = 0,
) -> HPOResult:
    """运行超参搜索。directions 默认 ["minimize"]（单目标）。

    sampler: "random"（自包含）| "optuna"（需装 optuna，TPE）。
    """
    directions = directions or ["minimize"]
    multi = len(directions) > 1

    if sampler == "optuna":
        return _optimize_optuna(objective, search_space, n_trials, directions, seed)

    rng = np.random.default_rng(seed)
    trials: list[Trial] = []
    for _ in range(n_trials):
        params = {name: _suggest(spec, rng) for name, spec in search_space.items()}
        out = objective(params)
        values = tuple(out) if isinstance(out, (tuple, list)) else (float(out),)
        trials.append(Trial(params=params, values=values))

    result = HPOResult(trials=trials, directions=directions)
    if multi:
        result.pareto_front = _pareto_front(trials, directions)
    else:
        d = directions[0]
        best = min(trials, key=lambda t: t.values[0] if d == "minimize" else -t.values[0])
        result.best_params, result.best_value = best.params, best.values[0]
    return result


def _optimize_optuna(objective, search_space, n_trials, directions, seed) -> HPOResult:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def _obj(trial):
        params = {}
        for name, spec in search_space.items():
            if spec[0] == "float":
                opts = spec[3] if len(spec) > 3 else {}
                params[name] = trial.suggest_float(name, spec[1], spec[2], log=bool(opts.get("log")))
            elif spec[0] == "int":
                params[name] = trial.suggest_int(name, spec[1], spec[2])
            else:
                params[name] = trial.suggest_categorical(name, spec[1])
        out = objective(params)
        return out

    study = optuna.create_study(
        directions=directions,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(_obj, n_trials=n_trials)

    trials = [Trial(params=t.params, values=tuple(t.values)) for t in study.trials
              if t.values is not None]
    result = HPOResult(trials=trials, directions=directions)
    if len(directions) > 1:
        result.pareto_front = [Trial(params=t.params, values=tuple(t.values))
                               for t in study.best_trials]
    else:
        result.best_params = study.best_params
        result.best_value = study.best_value
    return result
