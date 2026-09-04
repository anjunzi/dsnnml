# dsnnml/models/reduction/state_space.py
"""状态空间低阶模型基座 —— Krylov / 平衡截断的公共数学基础（方案 6.3.3.1）。

线性时不变（LTI）系统 `ẋ=Ax+Bu, y=Cx+Du`，频域传递函数矩阵：
    G(s) = C (sI − A)⁻¹ B + D ,   A∈ℝ^{n×n}, B∈ℝ^{n×m}, C∈ℝ^{p×n}, D∈ℝ^{p×m}
Krylov（矩匹配）与平衡截断（Gramian）都把全阶 (A,B,C,D) 降为 r≪n 阶的 (Â,B̂,Ĉ,D̂)，
本模块提供其公共载体与误差度量（H2 范数）。与 POD/DMD（数据驱动）不同，这两者是
**模型驱动**——输入是已知的全阶系统矩阵。内部用 float64 保数值精度。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import solve_continuous_lyapunov


@dataclass
class StateSpaceConfig:
    n_states: int
    n_inputs: int
    n_outputs: int


class StateSpaceModel(nn.Module):
    """LTI 状态空间模型 (A,B,C,D)，buffer 存矩阵（float64）。"""

    def __init__(self, A, B, C, D):
        super().__init__()
        A = torch.as_tensor(A, dtype=torch.float64)
        B = torch.as_tensor(B, dtype=torch.float64)
        C = torch.as_tensor(C, dtype=torch.float64)
        D = torch.as_tensor(D, dtype=torch.float64)
        if A.shape[0] != A.shape[1]:
            raise ValueError("A 必须方阵")
        n = A.shape[0]
        if B.shape[0] != n or C.shape[1] != n:
            raise ValueError("B/C 维度与 A 不一致")
        self.register_buffer("A", A)
        self.register_buffer("B", B)
        self.register_buffer("C", C)
        self.register_buffer("D", D)
        self.config = StateSpaceConfig(n_states=n, n_inputs=B.shape[1], n_outputs=C.shape[0])

    # ── 稳定性 ───────────────────────────────────────────────────
    def is_stable(self, tol: float = 1e-9) -> bool:
        """连续时间稳定（A 的特征值实部全 < 0）。"""
        eig = torch.linalg.eigvals(self.A)
        return bool((eig.real < -tol).all())

    # ── 传递函数 ─────────────────────────────────────────────────
    def transfer_function(self, s: torch.Tensor) -> torch.Tensor:
        """G(s)=C(sI−A)⁻¹B+D。s: (K,) 复数 → 返回 (K, p, m) 复数。"""
        s = torch.as_tensor(s, dtype=torch.cdouble).flatten()
        Ac = self.A.to(torch.cdouble)
        Bc = self.B.to(torch.cdouble)
        Cc = self.C.to(torch.cdouble)
        Dc = self.D.to(torch.cdouble)
        eye = torch.eye(Ac.shape[0], dtype=torch.cdouble)
        outs = []
        for sv in s:
            X = torch.linalg.solve(sv * eye - Ac, Bc)     # (n, m)
            outs.append(Cc @ X + Dc)                      # (p, m)
        return torch.stack(outs)

    # ── H2 范数（经 Lyapunov，A 须稳定）─────────────────────────
    def h2_norm(self) -> float:
        """‖G‖_H2 = sqrt(trace(C P Cᵀ))，A P + P Aᵀ + B Bᵀ = 0。需 A 稳定且 D=0。"""
        A = self.A.numpy()
        BBt = (self.B @ self.B.t()).numpy()
        P = solve_continuous_lyapunov(A, -BBt)
        P = torch.from_numpy(np.asarray(P, dtype=np.float64))
        val = torch.trace(self.C @ P @ self.C.t()).clamp(min=0.0)
        return float(torch.sqrt(val))


def block_diag2(M1: torch.Tensor, M2: torch.Tensor) -> torch.Tensor:
    """两矩阵分块对角拼接。"""
    n1, n2 = M1.shape[0], M2.shape[0]
    out = torch.zeros(n1 + n2, M1.shape[1] + M2.shape[1], dtype=M1.dtype)
    out[:n1, :M1.shape[1]] = M1
    out[n1:, M1.shape[1]:] = M2
    return out


def h2_relative_error(full: StateSpaceModel, reduced: StateSpaceModel) -> float:
    """相对 H2 误差 ‖G − Ĝ‖_H2 / ‖G‖_H2，经误差系统 (A_e,B_e,C_e) 的 H2 范数。"""
    A_e = block_diag2(full.A, reduced.A)
    B_e = torch.cat([full.B, reduced.B], dim=0)
    C_e = torch.cat([full.C, -reduced.C], dim=1)
    D_e = full.D - reduced.D
    err = StateSpaceModel(A_e, B_e, C_e, D_e)
    denom = max(full.h2_norm(), 1e-12)
    return err.h2_norm() / denom
