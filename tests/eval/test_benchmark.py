# tests/eval/test_benchmark.py
"""四级评估跑分台单测（方案 5.4.3）。"""


import pytest
import torch

from dsnnml.eval import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunner,
    MetricSpec,
    auc_score,
    f1_score,
    mape,
    max_rel_error,
    r2_score,
    rmse,
)


class TestMetrics:
    def test_r2_perfect(self):
        y = torch.randn(50)
        assert r2_score(y, y) == pytest.approx(1.0, abs=1e-6)

    def test_rmse_mape(self):
        y = torch.full((10,), 2.0)
        yp = torch.full((10,), 2.1)
        assert rmse(yp, y) == pytest.approx(0.1, abs=1e-5)
        assert mape(yp, y) == pytest.approx(5.0, abs=1e-3)

    def test_max_rel_error(self):
        y = torch.tensor([1.0, 1.0, 1.0])
        yp = torch.tensor([1.0, 1.0, 1.2])
        assert max_rel_error(yp, y) == pytest.approx(0.2, abs=1e-5)

    def test_f1_perfect(self):
        scores = torch.tensor([0.9, 0.8, 0.1, 0.2])
        labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
        assert f1_score(scores, labels) == pytest.approx(1.0)

    def test_auc_separates(self):
        scores = torch.tensor([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
        labels = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        assert auc_score(scores, labels) == pytest.approx(1.0)


class TestMetricSpec:
    def test_ge_pass_fail(self):
        y = torch.randn(50)
        spec = MetricSpec("R2", r2_score, threshold=0.97, direction="ge")
        assert spec.evaluate(y, y).passed                      # R²=1≥0.97
        noisy = y + torch.randn(50)
        assert not spec.evaluate(noisy, y).passed

    def test_le_pass(self):
        y = torch.full((10,), 2.0)
        spec = MetricSpec("MAPE", mape, threshold=1.0, direction="le")
        assert spec.evaluate(torch.full((10,), 2.005), y).passed   # 0.25%≤1%


class TestRunner:
    def _near_perfect(self, n=100):
        y = torch.randn(n, 2) + 10.0          # 远离 0，相对误差良定义
        return y + 0.001 * torch.randn(n, 2), y

    def test_all_rule_pass(self):
        runner = BenchmarkRunner([
            BenchmarkCase("Custom-Aero-BlackBox",
                          [MetricSpec("R2", r2_score, 0.97, "ge"),
                           MetricSpec("MaxRel", max_rel_error, 0.03, "le")],
                          pass_rule="all"),
        ])
        rep = runner.evaluate({"Custom-Aero-BlackBox": self._near_perfect()})
        assert isinstance(rep, BenchmarkReport)
        assert rep.all_passed

    def test_atleast_rule(self):
        # 基准测试集：≥3 指标中 ≥2 满足即过
        y = torch.randn(100, 1)
        yp = y + 0.5 * torch.randn(100, 1)        # 中等噪声：R² 一般，RMSE 大，MAPE 大
        case = BenchmarkCase(
            "基准", [
                MetricSpec("R2", r2_score, -10.0, "ge"),       # 宽松→过
                MetricSpec("RMSE", rmse, 0.6, "le"),           # 可能过
                MetricSpec("MAPE", mape, 1.0, "le"),           # 严苛→不过
            ],
            pass_rule="atleast", min_pass=2,
        )
        rep = BenchmarkRunner([case]).evaluate({"基准": (yp, y)})
        n_ok = sum(m.passed for m in rep.cases[0].metric_results)
        assert rep.cases[0].passed == (n_ok >= 2)

    def test_missing_case_fails(self):
        runner = BenchmarkRunner([
            BenchmarkCase("X", [MetricSpec("R2", r2_score, 0.9, "ge")]),
        ])
        rep = runner.evaluate({})                  # 未提供 X
        assert not rep.all_passed
        assert not rep.cases[0].passed

    def test_anomaly_case_f1_auc(self):
        scores = torch.cat([torch.rand(50) * 0.3 + 0.6, torch.rand(50) * 0.3])  # 异常高/正常低
        labels = torch.cat([torch.ones(50), torch.zeros(50)])
        case = BenchmarkCase("Custom-Aero-Anomaly",
                             [MetricSpec("F1", f1_score, 0.90, "ge"),
                              MetricSpec("AUC", auc_score, 0.95, "ge")],
                             pass_rule="all")
        rep = BenchmarkRunner([case]).evaluate({"Custom-Aero-Anomaly": (scores, labels)})
        assert rep.all_passed

    def test_report_format(self):
        runner = BenchmarkRunner([
            BenchmarkCase("c", [MetricSpec("R2", r2_score, 0.97, "ge")]),
        ])
        y = torch.randn(20, 1)
        rep = runner.evaluate({"c": (y, y)})
        s = rep.format()
        assert "四级评估" in s and "PASS" in s

    def test_unknown_rule_raises(self):
        runner = BenchmarkRunner([
            BenchmarkCase("c", [MetricSpec("R2", r2_score, 0.5, "ge")], pass_rule="zzz"),
        ])
        y = torch.randn(10, 1)
        with pytest.raises(ValueError, match="pass_rule"):
            runner.evaluate({"c": (y, y)})
