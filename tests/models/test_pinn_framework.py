# tests/models/test_pinn_framework.py
"""PINNConstraintFramework 单元测试"""

import pytest
import torch
import torch.nn as nn

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.models.pinn_framework import (
    EnergyBalanceConstraint,
    MassConservationConstraint,
    PINNConfig,
    PINNConstraintFramework,
    SFCConsistencyConstraint,
    TemperatureBoundConstraint,
    ThrustMonotonicityConstraint,
)


@pytest.fixture
def small_model() -> LSTMBlackbox:
    cfg = LSTMBlackboxConfig(
        input_dim=7, output_dim=3,
        hidden_dims=[16], seq_len=10, dropout=0.0,
    )
    return LSTMBlackbox(cfg)


@pytest.fixture
def constraints() -> list:
    return [
        TemperatureBoundConstraint(T4_idx=2, T3_idx=4, margin_K=50.0),
        ThrustMonotonicityConstraint(F_idx=0, Wf_idx=2),
        MassConservationConstraint(Wf_idx=2),
    ]


@pytest.fixture
def pinn(small_model, constraints) -> PINNConstraintFramework:
    return PINNConstraintFramework(
        base_model=small_model,
        constraints=constraints,
        config=PINNConfig(enabled=True, weight_strategy="fixed"),
    )


class TestConstraints:
    def test_temperature_bound_violation(self, small_model):
        c = TemperatureBoundConstraint(T4_idx=2, T3_idx=4, margin_K=50.0)
        # T4 < T3 + 50 → violation > 0
        y = torch.zeros(4, 3)
        y[:, 2] = 500.0   # T4 = 500
        x = torch.zeros(4, 7)
        x[:, 4] = 600.0   # T3 = 600
        r = c.residual(y, x, small_model)
        assert r.item() > 0, "应检测到温度约束违反"

    def test_temperature_bound_satisfied(self, small_model):
        c = TemperatureBoundConstraint(T4_idx=2, T3_idx=4, margin_K=50.0)
        y = torch.zeros(4, 3)
        y[:, 2] = 1000.0  # T4 = 1000
        x = torch.zeros(4, 7)
        x[:, 4] = 600.0   # T3 = 600，T4 > T3 + 50
        r = c.residual(y, x, small_model)
        assert r.item() == pytest.approx(0.0), "满足约束时残差应为 0"

    def test_mass_conservation_negative_wf(self, small_model):
        c = MassConservationConstraint(Wf_idx=2)
        y = torch.zeros(4, 3)
        x = torch.zeros(4, 7)
        x[:, 2] = -0.5    # Wf 为负 → violation
        r = c.residual(y, x, small_model)
        assert r.item() > 0

    def test_thrust_monotonicity_single_sample(self, small_model):
        """单样本无法比较，残差应为 0"""
        c = ThrustMonotonicityConstraint(F_idx=0, Wf_idx=2)
        y = torch.zeros(1, 3)
        x = torch.zeros(1, 7)
        r = c.residual(y, x, small_model)
        assert r.item() == pytest.approx(0.0)

    def test_sfc_consistency_satisfied(self, small_model):
        # F·SFC = Wf 恒等式严格成立时相对残差应为 0
        c = SFCConsistencyConstraint(F_idx=0, SFC_idx=1, Wf_idx=2)
        Wf = torch.tensor([1.0, 2.0, 1.5])
        F = torch.tensor([5.0e4, 6.0e4, 5.5e4])
        y = torch.zeros(3, 3)
        y[:, 0] = F
        y[:, 1] = Wf / F      # SFC = Wf / F
        x = torch.zeros(3, 7)
        x[:, 2] = Wf
        r = c.residual(y, x, small_model)
        assert r.item() == pytest.approx(0.0, abs=1e-5)

    def test_sfc_consistency_relative_violation(self, small_model):
        # F·SFC 比 Wf 大 10% → 相对残差应约为 0.10
        c = SFCConsistencyConstraint(F_idx=0, SFC_idx=1, Wf_idx=2)
        Wf = torch.tensor([2.0])
        F = torch.tensor([5.0e4])
        y = torch.zeros(1, 3)
        y[:, 0] = F
        y[:, 1] = 1.1 * Wf / F   # 乘积偏大 10%
        x = torch.zeros(1, 7)
        x[:, 2] = Wf
        r = c.residual(y, x, small_model)
        assert r.item() == pytest.approx(0.10, abs=1e-4)


class TestEnergyBalance:
    """燃烧室能量守恒约束（三大守恒之能量，0 维黑匣）。"""

    def _xy(self, T3, T4, Wf=2.0, W_air=None, n_in=7):
        T3 = torch.as_tensor(T3, dtype=torch.float32).reshape(-1)
        T4 = torch.as_tensor(T4, dtype=torch.float32).reshape(-1)
        b = T3.shape[0]
        y = torch.zeros(b, 3)
        y[:, 2] = T4                       # T4 在输出列 2
        x = torch.zeros(b, n_in)
        x[:, 4] = T3                       # T3 在输入列 4
        x[:, 2] = Wf                       # Wf 在输入列 2
        if W_air is not None:
            x[:, 5] = torch.as_tensor(W_air, dtype=torch.float32).reshape(-1)
        return x, y

    def test_implied_far_in_band_zero(self, small_model):
        # ΔT=800K → FAR_implied≈0.021 落在 [0.005,0.04] → 残差 0
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4)
        x, y = self._xy(T3=700.0, T4=1500.0)
        assert c.residual(y, x, small_model).item() == pytest.approx(0.0, abs=1e-6)

    def test_implied_far_too_low_penalized(self, small_model):
        # 温升过小（ΔT=100K → FAR≈0.0026 < 0.005）→ 正残差（能量释放不足）
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4)
        x, y = self._xy(T3=700.0, T4=800.0)
        assert c.residual(y, x, small_model).item() > 0.0

    def test_implied_far_too_high_penalized(self, small_model):
        # 温升过大（ΔT=2000K → FAR≈0.052 > 0.04）→ 正残差（超当量比）
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4)
        x, y = self._xy(T3=700.0, T4=2700.0)
        assert c.residual(y, x, small_model).item() > 0.0

    def test_strict_balance_satisfied(self, small_model):
        # 严格版：构造 Wf·LHV·η_b = W_air·cp·ΔT 精确成立 → 残差≈0
        cp, lhv, eta = 1100.0, 42.8e6, 0.98
        Wf, W_air, dT = 1.0, 50.0, None
        dT = Wf * lhv * eta / (W_air * cp)          # 反解使等式成立
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4, Wf_idx=2, W_air_idx=5)
        x, y = self._xy(T3=700.0, T4=700.0 + dT, Wf=Wf, W_air=W_air)
        assert c.residual(y, x, small_model).item() == pytest.approx(0.0, abs=1e-4)

    def test_strict_balance_mismatch(self, small_model):
        # 严格版：燃油能量比焓升多 20% → 相对残差≈0.20
        cp, lhv, eta = 1100.0, 42.8e6, 0.98
        W_air, dT = 50.0, 900.0
        q_absorb = W_air * cp * dT
        Wf = 1.2 * q_absorb / (lhv * eta)           # 燃油能量多 20%
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4, Wf_idx=2, W_air_idx=5)
        x, y = self._xy(T3=700.0, T4=700.0 + dT, Wf=Wf, W_air=W_air)
        assert c.residual(y, x, small_model).item() == pytest.approx(0.20, abs=1e-3)

    def test_differentiable(self, small_model):
        c = EnergyBalanceConstraint(T4_idx=2, T3_idx=4)
        x, y = self._xy(T3=700.0, T4=820.0)         # 略低于带 → 非零、可导
        y.requires_grad_(True)
        r = c.residual(y, x, small_model)
        r.backward()
        assert y.grad is not None


class TestPINNWrapper:
    def test_forward_same_as_base(self, pinn, small_model):
        """推理时 PINN 输出应与 base_model 完全相同"""
        x = torch.randn(4, 10, 7)
        pinn.eval()
        small_model.eval()
        with torch.no_grad():
            y_pinn = pinn(x)
            y_base = small_model(x)
        assert torch.allclose(y_pinn, y_base)

    def test_compute_loss_returns_dict(self, pinn):
        x = torch.randn(8, 10, 7)
        y = torch.randn(8, 10, 3)
        loss, breakdown = pinn.compute_loss(x, y)
        assert "loss_total" in breakdown
        assert "loss_data" in breakdown
        assert "weight_data" in breakdown
        for c_name in ["temperature_bound", "thrust_monotonicity", "mass_conservation"]:
            assert f"loss_{c_name}" in breakdown, f"缺少 {c_name} 损失项"

    def test_loss_is_scalar(self, pinn):
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        loss, _ = pinn.compute_loss(x, y)
        assert loss.shape == torch.Size([])

    def test_loss_is_differentiable(self, pinn):
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        pinn.train()
        loss, _ = pinn.compute_loss(x, y)
        loss.backward()
        # 检查梯度存在
        for p in pinn.base_model.parameters():
            if p.requires_grad:
                assert p.grad is not None, "模型参数应有梯度"
                break

    def test_weight_optimizer_params(self, pinn, constraints):
        params = pinn.get_weight_optimizer_params()
        # 应包含每个约束的权重 + data 权重
        assert len(params) == len(constraints) + 1

    def test_no_constraints(self, small_model):
        """无约束时应退化为普通数据损失"""
        pinn = PINNConstraintFramework(small_model, constraints=[])
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        loss, breakdown = pinn.compute_loss(x, y)
        assert loss.item() > 0
        assert "loss_data" in breakdown


class TestFixedWeights:
    def test_fixed_weights_applied(self, small_model):
        # fixed 策略下 breakdown 中的权重应等于 config.fixed_weights，而非 exp(0)=1
        c = SFCConsistencyConstraint()
        pinn = PINNConstraintFramework(
            small_model, [c],
            config=PINNConfig(
                weight_strategy="fixed",
                fixed_weights={"data": 2.0, "sfc_consistency": 7.0},
            ),
        )
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        _, breakdown = pinn.compute_loss(x, y)
        assert breakdown["weight_data"] == pytest.approx(2.0)
        assert breakdown["weight_sfc_consistency"] == pytest.approx(7.0)

    def test_fixed_weight_default_is_one(self, small_model):
        # fixed 策略但未指定某项权重 → 缺省 1.0
        c = SFCConsistencyConstraint()
        pinn = PINNConstraintFramework(
            small_model, [c],
            config=PINNConfig(weight_strategy="fixed", fixed_weights={}),
        )
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        _, breakdown = pinn.compute_loss(x, y)
        assert breakdown["weight_sfc_consistency"] == pytest.approx(1.0)

    def test_fixed_weights_not_in_graph(self, small_model):
        # fixed 模式下权重是常量，不应让 log_weights 产生梯度（否则会被推到 0 使约束失效）
        c = SFCConsistencyConstraint()
        pinn = PINNConstraintFramework(
            small_model, [c],
            config=PINNConfig(
                weight_strategy="fixed",
                fixed_weights={"data": 1.0, "sfc_consistency": 5.0},
            ),
        )
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        pinn.train()
        loss, _ = pinn.compute_loss(x, y)
        loss.backward()
        assert pinn.log_weights["sfc_consistency"].grad is None
        assert pinn.log_weight_data.grad is None


class TestReLoBRaLo:
    """ReLoBRaLo 自适应权重策略（方案 5.3.4，比 GradNorm 更稳的相对损失平衡）。"""

    def test_first_call_initializes_to_one(self):
        from dsnnml.models.pinn_framework import ReLoBRaLoWeightStrategy
        log_w = nn.ParameterDict({"physics": nn.Parameter(torch.tensor(0.3))})
        log_d = nn.Parameter(torch.tensor(0.5))
        strat = ReLoBRaLoWeightStrategy()
        strat.update_weights(log_w, log_d, {"physics": 1.0, "data": 1.0})
        # 首次调用记初始损失并把权重置 log(1)=0
        assert log_w["physics"].item() == pytest.approx(0.0, abs=1e-6)
        assert log_d.item() == pytest.approx(0.0, abs=1e-6)

    def test_lagging_term_gets_higher_weight(self):
        # data 持续下降、physics 停滞 → physics（相对落后）权重应高于 data
        from dsnnml.models.pinn_framework import ReLoBRaLoWeightStrategy
        log_w = nn.ParameterDict({"physics": nn.Parameter(torch.zeros(()))})
        log_d = nn.Parameter(torch.zeros(()))
        strat = ReLoBRaLoWeightStrategy(alpha=0.5, rho=1.0, seed=0)
        strat.update_weights(log_w, log_d, {"physics": 1.0, "data": 1.0})  # init
        for t in range(1, 12):
            strat.update_weights(
                log_w, log_d, {"physics": 1.0, "data": 0.9 ** t}
            )
        w_phys = torch.exp(log_w["physics"]).item()
        w_data = torch.exp(log_d).item()
        assert w_phys > w_data

    def test_weights_sum_preserved(self):
        # rho=1 时权重总和应守恒在 m（=项数）附近
        from dsnnml.models.pinn_framework import ReLoBRaLoWeightStrategy
        log_w = nn.ParameterDict({"a": nn.Parameter(torch.zeros(())),
                                  "b": nn.Parameter(torch.zeros(()))})
        log_d = nn.Parameter(torch.zeros(()))
        strat = ReLoBRaLoWeightStrategy(alpha=0.7, rho=1.0, seed=1)
        strat.update_weights(log_w, log_d, {"a": 1.0, "b": 1.0, "data": 1.0})
        for t in range(1, 8):
            strat.update_weights(
                log_w, log_d, {"a": 0.8 ** t, "b": 1.0, "data": 0.5 ** t}
            )
        total = (torch.exp(log_w["a"]) + torch.exp(log_w["b"]) + torch.exp(log_d)).item()
        assert total == pytest.approx(3.0, abs=0.3)

    def test_deterministic_with_seed(self):
        from dsnnml.models.pinn_framework import ReLoBRaLoWeightStrategy

        def run():
            lw = nn.ParameterDict({"p": nn.Parameter(torch.zeros(()))})
            ld = nn.Parameter(torch.zeros(()))
            s = ReLoBRaLoWeightStrategy(rho=0.7, seed=42)
            s.update_weights(lw, ld, {"p": 1.0, "data": 1.0})
            for t in range(1, 6):
                s.update_weights(lw, ld, {"p": 0.95 ** t, "data": 0.8 ** t})
            return torch.exp(lw["p"]).item(), torch.exp(ld).item()

        assert run() == pytest.approx(run())

    def test_framework_relobralo_updates_weights(self, small_model):
        # 框架集成：relobralo 策略下 update_loss_weights 应改变权重且保持为正
        c = SFCConsistencyConstraint()
        pinn = PINNConstraintFramework(
            small_model, [c],
            config=PINNConfig(enabled=True, weight_strategy="relobralo"),
        )
        assert pinn.relobralo is not None and pinn.gradnorm is None
        x = torch.randn(4, 10, 7)
        y = torch.randn(4, 10, 3)
        for _ in range(5):
            loss, breakdown = pinn.compute_loss(x, y)
            pinn.update_loss_weights(breakdown)
        assert torch.exp(pinn.log_weight_data).item() > 0
        assert torch.exp(pinn.log_weights["sfc_consistency"]).item() > 0
