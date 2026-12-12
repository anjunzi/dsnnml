# dsnnml/models/reduction/balanced_truncation.py
"""平衡截断（BT）—— 能控/能观 Gramian 降阶（方案 6.3.3.6）。

基于能控性与能观性平衡系统后截断小 Hankel 奇异值的状态。求解两个 Lyapunov 方程得
能控 Gramian W_c 与能观 Gramian W_o：
    A W_c + W_c Aᵀ + B Bᵀ = 0 ,    Aᵀ W_o + W_o A + Cᵀ C = 0
平方根法平衡后，Hankel 奇异值 σ₁≥…≥σ_n>0；截断到 r 阶，H∞ 误差有上界：
    ‖G − Ĝ‖_{H∞} ≤ 2·Σ_{i=r+1}^{n} σ_i
本项目把 BT 作为**校核方法**：当 BT 降阶结果与 POD/Krylov 差异超阈值时触发模态数自增。
需 A 稳定（Gramian 才存在）。内部 float64。
"""

from __future__ import annotations

import typing as _typing
from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky, solve_continuous_lyapunov

from .state_space import StateSpaceModel, h2_relative_error


class BTFitReport(NamedTuple):
    full_order: int
    reduced_order: int
    hankel_singular_values: _typing.List[float]
    hinf_error_bound: float                  # 2·Σ 尾部 σ
    h2_relative_error: float


class BalancedTruncationReducer:
    """平方根平衡截断（模型驱动，输入稳定的全阶 StateSpaceModel）。"""

    @classmethod
    def reduce(
        cls, ssm: StateSpaceModel, order: int
    ) -> _typing.Tuple[StateSpaceModel, BTFitReport]:
        reduced, report, _ = cls.reduce_with_projection(ssm, order)
        return reduced, report

    @classmethod
    def reduce_with_projection(
        cls, ssm: StateSpaceModel, order: int
    ) -> _typing.Tuple[StateSpaceModel, BTFitReport, _typing.Tuple[np.ndarray, np.ndarray]]:
        """Return the same reduction and actual (left, right) balancing transforms.

        The transforms come from this factorization, not a second fit. reduce()
        continues returning its original pair and the model buffers are unchanged.
        """
        if not ssm.is_stable():
            raise ValueError("平衡截断要求 A 稳定（Gramian 存在）")
        n = ssm.A.shape[0]
        if not 1 <= order < n:
            raise ValueError(f"order={order} 越界（须 1..{n-1}）")

        A = ssm.A.numpy()
        B = ssm.B.numpy()
        C = ssm.C.numpy()
        # 两个 Lyapunov：W_c（能控）、W_o（能观）
        Wc = solve_continuous_lyapunov(A, -(B @ B.T))
        Wo = solve_continuous_lyapunov(A.T, -(C.T @ C))

        # 平方根平衡：W_c=Lc Lcᵀ, W_o=Lo Loᵀ；SVD(Loᵀ Lc)=U Σ Vᵀ → Hankel σ=Σ
        Lc = cholesky(Wc + 1e-12 * np.eye(n), lower=True)
        Lo = cholesky(Wo + 1e-12 * np.eye(n), lower=True)
        U, sv, Vh = np.linalg.svd(Lo.T @ Lc)
        V = Vh.T

        r = order
        s_r = sv[:r]
        s_inv_sqrt = np.diag(1.0 / np.sqrt(s_r))
        Tr = Lc @ V[:, :r] @ s_inv_sqrt              # (n, r) 右变换
        Tl = Lo @ U[:, :r] @ s_inv_sqrt              # (n, r) 左变换

        Ar = Tl.T @ A @ Tr
        Br = Tl.T @ B
        Cr = C @ Tr
        Dr = ssm.D.numpy()
        reduced = StateSpaceModel(Ar, Br, Cr, Dr)

        bound = float(2.0 * sv[r:].sum())
        report = BTFitReport(
            full_order=n, reduced_order=r,
            hankel_singular_values=sv.tolist(),
            hinf_error_bound=bound,
            h2_relative_error=h2_relative_error(ssm, reduced),
        )
        return reduced, report, (Tl, Tr)
