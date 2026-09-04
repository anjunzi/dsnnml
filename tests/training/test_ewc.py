# tests/training/test_ewc.py
"""EWC 弹性权重巩固单测（方案 6.5.4 防灾难性遗忘）。"""

import torch
import torch.nn as nn

from dsnnml.training.online import EWC


def _mse(model, x, y):
    return torch.nn.functional.mse_loss(model(x), y)


class TestEWC:
    def test_penalty_zero_at_anchor(self):
        model = nn.Linear(4, 2)
        ewc = EWC(model, lambda_ewc=1.0)
        batches = [(torch.randn(8, 4), torch.randn(8, 2)) for _ in range(3)]
        ewc.consolidate(batches, _mse)
        # 刚 consolidate，参数=锚点 → 惩罚=0
        assert ewc.penalty().item() == 0.0

    def test_penalty_grows_when_params_move(self):
        model = nn.Linear(4, 2)
        ewc = EWC(model, lambda_ewc=1.0)
        ewc.consolidate([(torch.randn(8, 4), torch.randn(8, 2)) for _ in range(3)], _mse)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.5)
        assert ewc.penalty().item() > 0.0

    def test_fisher_nonnegative(self):
        model = nn.Linear(3, 1)
        ewc = EWC(model)
        ewc.consolidate([(torch.randn(8, 3), torch.randn(8, 1)) for _ in range(4)], _mse)
        for f in ewc.state.fisher.values():
            assert torch.all(f >= 0)

    def test_lambda_scales_penalty(self):
        model = nn.Linear(4, 2)
        e1 = EWC(model, lambda_ewc=1.0)
        e1.consolidate([(torch.randn(8, 4), torch.randn(8, 2)) for _ in range(3)], _mse)
        e2 = EWC(model, lambda_ewc=2.0)
        e2.state = e1.state
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.3)
        assert e2.penalty().item() == 2.0 * e1.penalty().item()

    def test_ewc_reduces_forgetting(self):
        # 旧任务训练→consolidate→新任务微调（带/不带 EWC），EWC 应更少遗忘旧任务。
        # 旧任务带标签噪声 → 收敛点残差非零 → 经验 Fisher 有意义（否则最优点处梯度≈0、F≈0）。
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        Xa = torch.randn(128, 4, generator=g)
        Wa = torch.randn(4, 2, generator=g)
        ya = Xa @ Wa + 0.3 * torch.randn(128, 2, generator=g)   # 噪声 → Fisher 非零
        Xb = torch.randn(128, 4, generator=g) + 3.0             # 工况漂移
        Wb = torch.randn(4, 2, generator=g)
        yb = Xb @ Wb

        def train_old(model):
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            for _ in range(300):
                opt.zero_grad()
                _mse(model, Xa, ya).backward()
                opt.step()

        def old_loss(model):
            with torch.no_grad():
                return _mse(model, Xa, ya).item()

        # 用同一初始化，公平对比
        torch.manual_seed(7)
        m_base = nn.Linear(4, 2)
        torch.manual_seed(7)
        m_ewc = nn.Linear(4, 2)

        train_old(m_base)
        train_old(m_ewc)

        # 基线：无 EWC 微调新任务
        opt = torch.optim.Adam(m_base.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            _mse(m_base, Xb, yb).backward()
            opt.step()
        base_old_after = old_loss(m_base)

        # EWC：consolidate 旧任务后微调
        ewc = EWC(m_ewc, lambda_ewc=5e3)
        ewc.consolidate([(Xa, ya)], _mse)
        opt = torch.optim.Adam(m_ewc.parameters(), lr=1e-2)
        for _ in range(150):
            opt.zero_grad()
            loss = _mse(m_ewc, Xb, yb) + ewc.penalty()
            loss.backward()
            opt.step()
        ewc_old_after = old_loss(m_ewc)

        # EWC 微调后旧任务损失上升幅度应明显小于基线（更少遗忘）
        assert ewc_old_after < base_old_after
