# tests/training/test_metrics.py
"""回归评估指标单元测试"""

import torch

from dsnnml.training.metrics import MetricResult, compute_metrics


class TestPerfectPrediction:
    def test_r2_one_when_exact(self):
        t = torch.randn(100, 3)
        m = compute_metrics(t.clone(), t.clone())
        assert m.r2 > 0.9999
        assert m.rmse < 1e-5
        assert m.max_error < 1e-5

    def test_per_variable_populated(self):
        t = torch.randn(50, 3)
        m = compute_metrics(t.clone(), t.clone(), ["F", "SFC", "T4"])
        assert set(m.per_variable.keys()) == {"F", "SFC", "T4"}
        for stats in m.per_variable.values():
            assert stats["r2"] > 0.9999


class TestKnownValues:
    def test_rmse_constant_offset(self):
        # 预测整体偏移 2.0：RMSE 与 MaxErr 都应为 2.0
        t = torch.arange(100, dtype=torch.float32).reshape(-1, 1)
        p = t + 2.0
        m = compute_metrics(p, t, ["x"])
        assert abs(m.rmse - 2.0) < 1e-4
        assert abs(m.max_error - 2.0) < 1e-4
        # 偏移远小于数据跨度，R² 仍很高但 < 1
        assert 0.99 < m.r2 < 1.0

    def test_r2_negative_when_worse_than_mean(self):
        # 预测偏移量远大于数据跨度 → R² 应为负
        t = torch.arange(10, dtype=torch.float32).reshape(-1, 1)
        p = t + 100.0
        m = compute_metrics(p, t, ["x"])
        assert m.r2 < 0.0

    def test_mape_computation(self):
        t = torch.full((10, 1), 100.0)
        p = torch.full((10, 1), 110.0)  # 10% 误差
        m = compute_metrics(p, t, ["x"])
        assert abs(m.mape - 0.10) < 1e-4

    def test_max_error_is_max_abs(self):
        t = torch.zeros(5, 1)
        p = torch.tensor([[1.0], [-3.0], [2.0], [0.5], [-1.0]])
        m = compute_metrics(p, t, ["x"])
        assert abs(m.max_error - 3.0) < 1e-5


class TestAggregation:
    def test_macro_average(self):
        # 两个变量 R² 不同，汇总应为均值
        t = torch.randn(200, 2)
        p = t.clone()
        p[:, 1] += torch.randn(200) * 0.5  # 第二个变量加噪声
        m = compute_metrics(p, t, ["a", "b"])
        manual = (m.per_variable["a"]["r2"] + m.per_variable["b"]["r2"]) / 2
        assert abs(m.r2 - manual) < 1e-5

    def test_flattens_sequence_dims(self):
        # (N, T, D) 应被展平为 (N*T, D)
        t = torch.randn(8, 16, 3)
        m = compute_metrics(t.clone(), t.clone(), ["F", "SFC", "T4"])
        assert isinstance(m, MetricResult)
        assert m.r2 > 0.9999

    def test_default_var_names(self):
        t = torch.randn(20, 3)
        m = compute_metrics(t.clone(), t.clone())
        assert set(m.per_variable.keys()) == {"out_0", "out_1", "out_2"}


def test_summary_renders():
    t = torch.randn(30, 3)
    m = compute_metrics(t.clone(), t.clone(), ["F", "SFC", "T4"])
    text = m.summary()
    assert "R²=" in text
    assert "F" in text and "SFC" in text and "T4" in text


class TestMAE:
    def test_mae_value(self):
        t = torch.zeros(10, 1)
        p = torch.full((10, 1), 0.5)
        m = compute_metrics(p, t)
        assert abs(m.mae - 0.5) < 1e-6
        assert abs(m.per_variable["out_0"]["mae"] - 0.5) < 1e-6

    def test_mae_in_summary(self):
        m = compute_metrics(torch.randn(20, 2), torch.randn(20, 2))
        assert "MAE=" in m.summary()
