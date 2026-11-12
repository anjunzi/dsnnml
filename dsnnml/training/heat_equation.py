"""Fixed 1-D heat equation, not an arbitrary user-expression evaluator.

The caller supplies a pointwise differentiable coordinate model u(x,t).
Batch-dependent networks (attention across points, batch statistics) do not
satisfy this interface: summed-output autograd assumes independent rows.
This module does not instantiate a network, train it, or claim a service recipe.
"""

import math

import torch


def heat_residual(model, xt, alpha):
    """Return signed u_t - alpha*u_xx per point, preserving parameter gradients.

Coordinates are unnormalised physical (x,t), shape (N,2). The model must return
one scalar per row (N,1), using the same floating dtype/device. The caller owns
domain/boundary conditions and units; alpha has units length²/time.
Constant and affine coordinate dependence have zero missing derivatives.
Selection callers may detach the result; loss callers must not detach it.
"""
    try:
        valid_alpha = type(alpha) in (int, float) and math.isfinite(alpha) and alpha > 0
    except OverflowError:
        valid_alpha = False
    if not valid_alpha:
        raise ValueError("热扩散率 alpha 必须为有限正数")
    if (not isinstance(xt, torch.Tensor) or xt.layout != torch.strided
            or xt.dtype not in (torch.float32, torch.float64)
            or xt.ndim != 2 or xt.shape[1] != 2 or xt.shape[0] < 1
            or not torch.isfinite(xt).all()):
        raise ValueError("热传导坐标必须为有限浮点 (N,2) 矩阵，列顺序为 x,t")
    with torch.enable_grad():
        coordinates = xt.detach().clone().requires_grad_(True)
        u = model(coordinates)
        if (not isinstance(u, torch.Tensor) or u.shape != (len(xt), 1)
                or u.dtype != xt.dtype or u.device != xt.device or not torch.isfinite(u).all()):
            raise ValueError("热传导模型必须返回同类型同设备的有限 (N,1) 标量场")

        def derivative(value):
            if not value.requires_grad:
                return coordinates * 0
            result = torch.autograd.grad(value, coordinates, torch.ones_like(value),
                                         create_graph=True, allow_unused=True)[0]
            return coordinates * 0 if result is None else result

        first = derivative(u)
        second = derivative(first[:, :1])[:, :1]
        residual = first[:, 1:2] - alpha * second
        if not torch.isfinite(residual).all():
            raise ValueError("热传导自动微分残差非有限")
        return residual
