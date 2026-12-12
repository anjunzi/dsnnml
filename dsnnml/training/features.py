# dsnnml/training/features.py
"""特征参数标记 —— 无量纲数 / 相似律参数（方案表5-9 特征参数标记工具）。

航空发动机建模常用**相似换算/无量纲**特征，让模型在不同进气条件下可比、泛化更好：
  · 换算转速  N_corr = N / √(T/T_ref)                （相似律：转速随进气总温折合）
  · 换算流量  W_corr = W·√(T/T_ref) / (P/P_ref)       （相似律：流量随总温/总压折合）
  · 压比/温比 PR = P_out/P_in、TR = T_out/T_in
  · 折合压力/温度 P/P_ref、T/T_ref（无量纲化到参考状态）
参考状态默认 ISA 海平面（T_ref=288.15K，P_ref=101325Pa）。配方(recipe)声明式：给出特征名 +
类型 + 输入变量名，`mark()` 逐条计算并追加到数据字典。纯张量、可批，不改原变量。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass

import torch


@dataclass
class FeatureConfig:
    t_ref: float = 288.15                    # 参考总温 K（ISA 海平面）
    p_ref: float = 101325.0                  # 参考总压 Pa
    eps: float = 1e-8


class FeatureMarker:
    """相似律/无量纲特征标记器（配方驱动）。"""

    def __init__(self, config: _typing.Union[FeatureConfig, None] = None):
        self.config = config or FeatureConfig()

    # ── 单项相似换算 ────────────────────────────────────────────
    def corrected_speed(self, N: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """换算转速 N/√(T/T_ref)。"""
        return N / torch.sqrt(T / self.config.t_ref).clamp_min(self.config.eps)

    def corrected_flow(self, W: torch.Tensor, T: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """换算流量 W·√(T/T_ref)/(P/P_ref)。"""
        return W * torch.sqrt(T / self.config.t_ref) / (P / self.config.p_ref).clamp_min(self.config.eps)

    def ratio(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """比值 a/b（压比/温比等）。"""
        return a / (b + self.config.eps)

    def reduced(self, x: torch.Tensor, ref: float) -> torch.Tensor:
        """无量纲化 x/ref（折合压力/温度）。"""
        return x / ref

    # ── 配方批量标记 ────────────────────────────────────────────
    def mark(self, data: _typing.Dict[str, torch.Tensor], recipes: _typing.List[dict]) -> _typing.Dict[str, torch.Tensor]:
        """按配方追加特征。data: {变量名: 张量}；recipes: 每条 {name, type, ...输入变量名}。

        支持 type：corrected_speed(N,T) / corrected_flow(W,T,P) / ratio(a,b) /
        reduced_pressure(x) / reduced_temperature(x)。返回新字典（含原变量 + 新特征）。
        """
        out = dict(data)
        for r in recipes:
            name, kind = r["name"], r["type"]
            if kind == "corrected_speed":
                out[name] = self.corrected_speed(data[r["N"]], data[r["T"]])
            elif kind == "corrected_flow":
                out[name] = self.corrected_flow(data[r["W"]], data[r["T"]], data[r["P"]])
            elif kind == "ratio":
                out[name] = self.ratio(data[r["a"]], data[r["b"]])
            elif kind == "reduced_pressure":
                out[name] = self.reduced(data[r["x"]], self.config.p_ref)
            elif kind == "reduced_temperature":
                out[name] = self.reduced(data[r["x"]], self.config.t_ref)
            else:
                raise ValueError(f"未知特征类型 {kind}")
        return out
