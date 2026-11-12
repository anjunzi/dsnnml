# tests/models/test_pinn_heat1d.py
"""1D 热传导 PINN 基准的快速冒烟测试（方案 5.3.6 标准算例的 CI 守门）。

完整基准由 `scripts/pinn_heat1d_benchmark.py` 单独运行；其当前 CLI 使用
mean|残差|≤1e-3 / MAPE≤0.5% 判定，内部/全网格 max 单列诊断。
本文件不证明上述完整精度门槛达标，只通过短训练检查：
自动微分 PDE 残差 + RAR 自适应配点 + ReLoBRaLo 三项串起来能跑、且损失在下降。
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

# 脚本不是包模块，按路径加载
_SCRIPT = Path(__file__).parent.parent.parent / "scripts" / "pinn_heat1d_benchmark.py"
_spec = importlib.util.spec_from_file_location("pinn_heat1d_benchmark", _SCRIPT)
heat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(heat)


def test_analytical_satisfies_pde():
    # 解析解应让 PDE 残差≈0（用解析解构造的"模型"做一致性自检）
    alpha = 0.1
    x = torch.rand(64, 1)
    t = torch.rand(64, 1)
    xt = torch.cat([x, t], dim=1)

    class Exact(torch.nn.Module):
        def forward(self, xt):
            return heat.analytical(xt[:, 0:1], xt[:, 1:2], alpha)

    r = heat.pde_residual(Exact(), xt, alpha)
    assert r.abs().max().item() < 1e-4


def test_pde_residual_shape_and_grad():
    model = heat.HeatPINN(hidden=16, layers=2)
    xt = torch.rand(32, 2)
    r = heat.pde_residual(model, xt, alpha=0.1)
    assert r.shape == (32, 1)
    assert torch.isfinite(r).all()


@pytest.mark.parametrize("strategy,use_rar", [("relobralo", True), ("fixed", False)])
def test_short_training_runs_and_improves(strategy, use_rar):
    # 短训：跑通三件套，末端解应明显逼近解析解（乱初始化 RMSE~0.3）
    m = heat.train_heat1d(
        epochs=400, hidden=32, layers=3, n_collocation=600, n_boundary=100,
        strategy=strategy, use_rar=use_rar, lbfgs_steps=0, verbose=False, seed=0,
    )
    assert math.isfinite(m["max_residual"])
    assert math.isfinite(m["max_residual_interior"])
    assert math.isfinite(m["mape_pct"])
    # 内部 max 应 ≤ 全网格 max（剔除角点尖峰）
    assert m["max_residual_interior"] <= m["max_residual"] + 1e-9
    # 400 epoch 不求达标（≤1e-3 留给完整脚本），只验训练有效：RMSE 远优于 ~0.3 初始
    assert m["rmse"] < 0.08


def test_rar_residual_fn_works_under_no_grad():
    # RAR 在 no_grad 外层调用残差函数；PDE 残差需内部 enable_grad 才能算
    model = heat.HeatPINN(hidden=16, layers=2)
    fn = heat._rar_residual_fn(model, alpha=0.1)
    with torch.no_grad():
        res = fn(torch.rand(50, 2))
    assert res.shape == (50,)
    assert torch.isfinite(res).all()


@pytest.mark.parametrize("strategy,use_rar", [("relobralo", True), ("fixed", False)])
def test_two_epoch_contract(monkeypatch, strategy, use_rar):
    original_evaluate = heat.evaluate
    monkeypatch.setattr(heat, "evaluate", lambda model, alpha, T, dev:
                        original_evaluate(model, alpha, T, dev, n_x=5, n_t=5))
    refinements = []
    original_refine = heat.RARSampler.refine

    def refine(sampler, points, residual_fn):
        result = original_refine(sampler, points, residual_fn)
        refinements.append((len(points), len(result)))
        return result

    monkeypatch.setattr(heat.RARSampler, "refine", refine)
    metrics = heat.train_heat1d(epochs=2, hidden=4, layers=1, n_collocation=3,
                               n_boundary=2, strategy=strategy, use_rar=use_rar,
                               lbfgs_steps=0, verbose=False)
    assert math.isfinite(metrics["rmse"])
    assert refinements == ([(3, 4)] if use_rar else [])


def test_unimplemented_strategy_rejected_before_rng_change():
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="gradnorm"):
        heat.train_heat1d(strategy="gradnorm")
    assert torch.equal(before, torch.get_rng_state())
