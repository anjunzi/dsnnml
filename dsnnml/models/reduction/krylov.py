# dsnnml/models/reduction/krylov.py
"""Krylov 子空间降阶 —— Arnoldi 矩匹配（方案 6.3.3.5）。

适用于试验舱/进气管路的线性/弱非线性系统，核心优势是**矩匹配**保持输入输出传递特性。
在展开点 σ 处做（移位求逆）Arnoldi，构造 r 阶 Krylov 子空间的正交基 V_r，投影得降阶系统：
    Â = V_rᵀ A V_r,  B̂ = V_rᵀ B,  Ĉ = C V_r,  D̂ = D
降阶系统传递函数在 σ 处的前 r 个矩与原系统匹配 → 中低频段逼近精度极高。验收：H2 误差≤5%。

默认 σ=0（低频矩匹配，子空间 span{A⁻¹b, A⁻²b, …, A⁻ʳb}）；SISO（B 取首列为起始向量）。
"""

from __future__ import annotations

import typing as _typing
from typing import NamedTuple

import torch

from .state_space import StateSpaceModel, h2_relative_error


class KrylovFitReport(NamedTuple):
    full_order: int
    reduced_order: int
    expansion_point: float
    h2_relative_error: float


class KrylovReducer:
    """Arnoldi 矩匹配降阶（模型驱动，输入全阶 StateSpaceModel）。"""

    @classmethod
    def reduce(
        cls,
        ssm: StateSpaceModel,
        order: int,
        *,
        expansion_point: float = 0.0,
        tol: float = 1e-12,
    ) -> _typing.Tuple[StateSpaceModel, KrylovFitReport]:
        """把全阶 ssm 降到 order 阶。expansion_point=σ（默认 0，低频矩匹配）。"""
        reduced, report, _ = cls.reduce_with_projection(
            ssm, order, expansion_point=expansion_point, tol=tol,
        )
        return reduced, report

    @classmethod
    def reduce_with_projection(
        cls,
        ssm: StateSpaceModel,
        order: int,
        *,
        expansion_point: float = 0.0,
        tol: float = 1e-12,
    ) -> _typing.Tuple[StateSpaceModel, KrylovFitReport, _typing.Tuple[torch.Tensor, torch.Tensor]]:
        """Return the same reduction plus its actual (left, right) projection.

        Capture the basis from this computation; never re-fit to reconstruct evidence.
        The existing reduce() pair and the reduced model state_dict stay unchanged.
        """
        A = ssm.A
        n = A.shape[0]
        if not 1 <= order < n:
            raise ValueError(f"order={order} 越界（须 1..{n-1}）")
        b = ssm.B[:, 0:1].to(torch.float64)               # SISO 起始向量 (n,1)

        # 移位求逆算子 M = (A − σI)⁻¹；σ=0 → A⁻¹
        eye = torch.eye(n, dtype=torch.float64)
        M = torch.linalg.inv(A - expansion_point * eye)

        # 修正 Gram-Schmidt Arnoldi：基 span{M b, M²b, …}
        v = M @ b
        v = v / v.norm().clamp_min(tol)
        V = [v]
        for _ in range(order - 1):
            w = M @ V[-1]
            for vi in V:                                  # 对已有基正交化
                w = w - (vi.transpose(0, 1) @ w) * vi
            nrm = w.norm()
            if nrm < tol:                                 # 子空间提前耗尽
                break
            V.append(w / nrm)
        Vr = torch.cat(V, dim=1)                          # (n, r')

        Ar = Vr.t() @ A @ Vr
        Br = Vr.t() @ ssm.B
        Cr = ssm.C @ Vr
        Dr = ssm.D
        reduced = StateSpaceModel(Ar, Br, Cr, Dr)
        report = KrylovFitReport(
            full_order=n, reduced_order=Vr.shape[1],
            expansion_point=float(expansion_point),
            h2_relative_error=h2_relative_error(ssm, reduced) if ssm.is_stable() else float("nan"),
        )
        return reduced, report, (Vr, Vr)
