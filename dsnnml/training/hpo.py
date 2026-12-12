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
import typing as _typing

import copy
import math
import time
from dataclasses import dataclass, field
from numbers import Real
from typing import Callable

import numpy as np


@dataclass
class Trial:
    params: dict
    values: _typing.Tuple[float, ...]


@dataclass
class HPOResult:
    trials: _typing.List[Trial]
    directions: _typing.List[str]
    best_params: _typing.Union[dict, None] = None          # 单目标最优
    best_value: _typing.Union[float, None] = None
    pareto_front: _typing.List[Trial] = field(default_factory=list)  # 多目标非支配解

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


def _validated_space(space):
    """One owned parameter contract for random and optional TPE backends."""
    if not isinstance(space, dict) or not space:
        raise ValueError("search_space must be a nonempty dictionary")
    for name, spec in space.items():
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("search parameter names must be nonempty strings")
        if not isinstance(spec, (tuple, list)) or not spec:
            raise ValueError("search parameter specification must be a sequence")
        kind = spec[0]
        if kind == "categorical":
            if len(spec) != 2 or not isinstance(spec[1], (tuple, list)) or not spec[1]:
                raise ValueError("categorical choices must be nonempty")
            choices = spec[1]
            if any(v is not None and (type(v) not in (bool, int, float, str)
                                     or type(v) is float and not math.isfinite(v)) for v in choices):
                raise ValueError("categorical choices must be finite primitive values")
            if any(value in choices[:index] for index, value in enumerate(choices)):
                raise ValueError("categorical choices must be unique")
        elif kind == "int":
            if (len(spec) != 3 or any(type(v) is not int for v in spec[1:])
                    or not -(2**63) <= spec[1] <= spec[2] < 2**63 - 1):
                raise ValueError("integer search bounds must be ordered int64 values")
        elif kind == "float":
            if (len(spec) not in (3, 4) or any(type(v) not in (int, float) or not math.isfinite(v) for v in spec[1:3])
                    or spec[1] > spec[2] or not math.isfinite(spec[2] - spec[1])):
                raise ValueError("float search bounds must be finite and ordered")
            options = spec[3] if len(spec) == 4 else {}
            if (not isinstance(options, dict) or set(options) - {"log"}
                    or "log" in options and type(options["log"]) is not bool
                    or options.get("log", False) and spec[1] <= 0):
                raise ValueError("float log option requires bool and positive bounds")
        else:
            raise ValueError(f"未知超参类型 {kind}")
    return copy.deepcopy(space)


def _dominates(a: tuple, b: tuple, directions: _typing.List[str]) -> bool:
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


def _pareto_front(trials: _typing.List[Trial], directions: _typing.List[str]) -> _typing.List[Trial]:
    front = []
    for t in trials:
        if not any(_dominates(o.values, t.values, directions) for o in trials if o is not t):
            front.append(t)
    return front


def _objective_values(out, directions):
    """Reject incomplete/nonfinite evidence before ranking any candidate."""
    values = tuple(out) if isinstance(out, (tuple, list)) else (out,)
    if len(values) != len(directions):
        raise ValueError("objective values must match directions")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
           or not math.isfinite(v) for v in values):
        raise ValueError("objective values must be finite real numbers")
    return tuple(float(v) for v in values)


def _budget_check(timeout_seconds, cancellation_token):
    """One monotonic budget per library call, shared across all evaluations."""
    started = time.monotonic()
    if timeout_seconds is not None and (
        type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and positive")
    if cancellation_token is not None and not callable(getattr(cancellation_token, "raise_if_requested", None)):
        raise ValueError("cancellation_token requires raise_if_requested")
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("hpo_objective_boundary")
        if timeout_seconds is not None and time.monotonic() - started >= timeout_seconds:
            raise TimeoutError("HPO cooperative time budget exhausted")
    return check


def optimize(
    objective: Callable[[dict], _typing.Union[float, tuple]],
    search_space: dict,
    *,
    n_trials: int = 50,
    directions: _typing.Union[_typing.List[str], None] = None,
    sampler: str = "random",
    seed: int = 0,
    timeout_seconds: _typing.Union[float, None] = None,
    cancellation_token=None,
) -> HPOResult:
    """运行超参搜索。directions 默认 ["minimize"]（单目标）。

    sampler: "random"（自包含）| "optuna"（需装 optuna，TPE）。
    timeout_seconds 为整个调用的协作预算，目标调用前后检查；不能抢占目标。
    cancellation_token 使用既有 raise_if_requested(safe_point) 合同。
    """
    check = _budget_check(timeout_seconds, cancellation_token)
    original_objective = objective
    def bounded_objective(params):
        check()
        result = original_objective(params)
        check()
        return result
    if not callable(original_objective):
        raise ValueError("objective must be callable")
    objective = bounded_objective
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if sampler not in ("random", "optuna"):
        raise ValueError("sampler must be random or optuna")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    search_space = _validated_space(search_space)
    if directions is None:
        directions = ["minimize"]
    if not isinstance(directions, (list, tuple)) or not directions or any(
        d not in ("minimize", "maximize") for d in directions
    ):
        raise ValueError("directions must contain minimize or maximize")
    directions = list(directions)
    multi = len(directions) > 1
    check()

    if sampler == "optuna":
        result = _optimize_optuna(objective, search_space, n_trials, directions, seed)
        check()
        return result

    rng = np.random.default_rng(seed)
    trials: _typing.List[Trial] = []
    for _ in range(n_trials):
        params = {name: _suggest(spec, rng) for name, spec in search_space.items()}
        out = objective(copy.deepcopy(params))
        values = _objective_values(out, directions)
        trials.append(Trial(params=params, values=values))

    result = HPOResult(trials=trials, directions=directions)
    if multi:
        result.pareto_front = _pareto_front(trials, directions)
    else:
        d = directions[0]
        best = min(trials, key=lambda t: t.values[0] if d == "minimize" else -t.values[0])
        result.best_params, result.best_value = best.params, best.values[0]
    check()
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
        out = objective(copy.deepcopy(params))
        values = _objective_values(out, directions)
        return values if len(values) > 1 else values[0]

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
