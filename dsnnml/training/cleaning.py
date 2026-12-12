# dsnnml/training/cleaning.py
"""数据清洗 —— 异常值检测 + 缺失值处理（方案表5-9 数据清洗处理工具）。

真实试验数据接入前的预处理：剔除传感器异常跳变/超量程、填补缺失。提供三种异常值检测法
与可配置处理动作：

  检测：3σ（均值±nσ）/ IQR（四分位距 Q1−k·IQR ~ Q3+k·IQR）/ Grubbs（单点离群假设检验，迭代）
  缺失处理：linear 插值 / 前向填充 / 均值填充
  异常处理：插值（置 NaN 再线性插值）/ 截断到检测边界 / 仅标记为 NaN

逐列独立处理（各传感器通道）。与 `parquet_validate`（只体检不改数据）互补：本组件实际清洗。
"""

from __future__ import annotations

import math
import typing as _typing
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from scipy.stats import t as t_dist


@dataclass
class CleanConfig:
    outlier_method: str = "3sigma"          # "3sigma" | "iqr" | "grubbs"
    n_sigma: float = 3.0
    iqr_k: float = 1.5
    grubbs_alpha: float = 0.05
    outlier_action: str = "interpolate"     # "interpolate" | "clip" | "nan"
    missing_action: str = "interpolate"     # "interpolate" | "ffill" | "mean"


class CleanReport(NamedTuple):
    n_rows: int
    n_cols: int
    n_missing: int                          # 原始缺失（NaN）数
    n_outliers: int                         # 检出异常值数
    outlier_method: str


def _outlier_mask_3sigma(col: np.ndarray, n_sigma: float) -> np.ndarray:
    m, s = np.nanmean(col), np.nanstd(col)
    if s == 0:
        return np.zeros_like(col, dtype=bool)
    return np.abs(col - m) > n_sigma * s


def _outlier_mask_iqr(col: np.ndarray, k: float) -> np.ndarray:
    q1, q3 = np.nanpercentile(col, 25), np.nanpercentile(col, 75)
    iqr = q3 - q1
    if iqr == 0:
        return np.zeros_like(col, dtype=bool)
    return (col < q1 - k * iqr) | (col > q3 + k * iqr)


def _grubbs_critical(n: int, alpha: float) -> float:
    if n < 3:
        return float("inf")
    p = 1 - alpha / (2 * n)
    tc = t_dist.ppf(p, n - 2)
    return ((n - 1) / math.sqrt(n)) * math.sqrt(tc**2 / (n - 2 + tc**2))


def _outlier_mask_grubbs(col: np.ndarray, alpha: float) -> np.ndarray:
    """迭代 Grubbs：每轮检出最大偏离点，超临界即标记并剔除，直至无离群。"""
    mask = np.zeros_like(col, dtype=bool)
    work = col.copy()
    idx_map = np.arange(col.shape[0])
    valid = ~np.isnan(work)
    work, idx_map = work[valid], idx_map[valid]
    while work.shape[0] >= 3:
        m, s = work.mean(), work.std(ddof=1)
        if s == 0:
            break
        dev = np.abs(work - m)
        i = int(np.argmax(dev))
        G = dev[i] / s
        if G > _grubbs_critical(work.shape[0], alpha):
            mask[idx_map[i]] = True
            work = np.delete(work, i)
            idx_map = np.delete(idx_map, i)
        else:
            break
    return mask


def _interp_nan(col: np.ndarray) -> np.ndarray:
    """对 NaN 位置做线性插值（端点用最近有效值外推）。"""
    out = col.copy()
    nan = np.isnan(out)
    if nan.all():
        return np.zeros_like(out)
    valid = ~nan
    out[nan] = np.interp(np.flatnonzero(nan), np.flatnonzero(valid), out[valid])
    return out


class DataCleaner:
    """逐列异常值检测 + 缺失处理。"""

    def __init__(self, config: _typing.Union[CleanConfig, None] = None):
        self.config = config or CleanConfig()
        if self.config.outlier_method not in ("3sigma", "iqr", "grubbs"):
            raise ValueError("outlier_method 仅 3sigma/iqr/grubbs")

    def detect_outliers(self, col: torch.Tensor) -> torch.Tensor:
        """单列异常掩码（bool）。"""
        c = col.detach().cpu().numpy().astype(np.float64)
        if self.config.outlier_method == "3sigma":
            m = _outlier_mask_3sigma(c, self.config.n_sigma)
        elif self.config.outlier_method == "iqr":
            m = _outlier_mask_iqr(c, self.config.iqr_k)
        else:
            m = _outlier_mask_grubbs(c, self.config.grubbs_alpha)
        return torch.from_numpy(m)

    def _handle_missing(self, col: np.ndarray) -> np.ndarray:
        if self.config.missing_action == "ffill":
            out = col.copy()
            for i in range(1, len(out)):
                if np.isnan(out[i]):
                    out[i] = out[i - 1]
            return _interp_nan(out)            # 残余前导 NaN 再插值
        if self.config.missing_action == "mean":
            out = col.copy()
            out[np.isnan(out)] = np.nanmean(col)
            return out
        return _interp_nan(col)

    def clean(self, X: torch.Tensor) -> _typing.Tuple[torch.Tensor, CleanReport]:
        """清洗 (T,) 或 (T, C)：先处理缺失，再检测+处理异常。返回 (清洗后, 报告)。"""
        x = X.detach().cpu().numpy().astype(np.float64)
        single = x.ndim == 1
        M = x[:, None] if single else x
        T, C = M.shape
        n_missing = int(np.isnan(M).sum())
        n_outliers = 0
        out = np.empty_like(M)
        for c in range(C):
            col = self._handle_missing(M[:, c])
            mask = self.detect_outliers(torch.from_numpy(col)).numpy()
            n_outliers += int(mask.sum())
            if self.config.outlier_action == "nan":
                col[mask] = np.nan
            elif self.config.outlier_action == "clip":
                m, s = col.mean(), col.std()
                if self.config.outlier_method == "iqr":
                    q1, q3 = np.percentile(col, 25), np.percentile(col, 75)
                    iqr = q3 - q1
                    lo, hi = q1 - self.config.iqr_k * iqr, q3 + self.config.iqr_k * iqr
                else:
                    lo, hi = m - self.config.n_sigma * s, m + self.config.n_sigma * s
                col = np.clip(col, lo, hi)
            else:  # interpolate
                col_nan = col.copy()
                col_nan[mask] = np.nan
                col = _interp_nan(col_nan)
            out[:, c] = col
        res = torch.from_numpy(out[:, 0] if single else out).to(X.dtype)
        return res, CleanReport(
            n_rows=T, n_cols=C, n_missing=n_missing,
            n_outliers=n_outliers, outlier_method=self.config.outlier_method,
        )
