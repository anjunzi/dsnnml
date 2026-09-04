# tests/training/test_validation.py
"""黑匣验证体系单测（方案 6.4.4 外插 / 6.4.5 虚拟试验点 k 折）。

用线性最小二乘回归作模型无关验证：线性数据上外插优雅、k 折达标占比高；非线性/噪声场景退化。
"""

import torch

from dsnnml.training.validation import (
    ExtrapolationReport,
    VirtualTestReport,
    extrapolation_validation,
    virtual_test_point_validation,
)


def _lstsq_fit(X, y):
    # 带偏置的最小二乘：返回权重 (d+1, p)
    Xb = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
    w, *_ = torch.linalg.lstsq(Xb, y)
    return w


def _predict_with(w):
    def f(X):
        Xb = torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)
        return Xb @ w
    return f


class TestExtrapolation:
    def test_linear_extrapolates_gracefully(self):
        # 线性真值 → 线性模型外插范围外 10% 几乎无误差，性能下降≈0
        g = torch.Generator().manual_seed(0)
        W = torch.randn(3, 2, generator=g)
        X_in = (torch.rand(200, 3, generator=g) * 2 - 1)        # [-1,1]
        y_in = X_in @ W + 0.5
        X_out = torch.rand(50, 3, generator=g) * 0.1 + 1.0      # [1,1.1] 范围外10%
        y_out = X_out @ W + 0.5
        w = _lstsq_fit(X_in, y_in)
        rep = extrapolation_validation(_predict_with(w), X_in, y_in, X_out, y_out, threshold=0.05)
        assert isinstance(rep, ExtrapolationReport)
        assert rep.passed
        assert rep.perf_drop < 0.05
        assert rep.out_range_r2 > 0.95

    def test_nonlinear_extrapolation_degrades(self):
        # 指数真值（曲率强、远离 0）→ 线性模型在范围外退化明显，性能下降超阈值
        g = torch.Generator().manual_seed(1)
        X_in = (torch.rand(200, 1, generator=g) * 2 - 1)        # [-1,1]
        y_in = torch.exp(X_in)                                  # [0.37, 2.72]，远离 0
        X_out = torch.rand(50, 1, generator=g) * 1.0 + 1.5      # [1.5,2.5] 远外插
        y_out = torch.exp(X_out)
        w = _lstsq_fit(X_in, y_in)
        rep = extrapolation_validation(_predict_with(w), X_in, y_in, X_out, y_out, threshold=0.05)
        assert not rep.passed
        assert rep.perf_drop > 0.05

    def test_format_text(self):
        g = torch.Generator().manual_seed(2)
        X = torch.rand(50, 2, generator=g)
        y = X @ torch.randn(2, 1, generator=g)
        w = _lstsq_fit(X, y)
        rep = extrapolation_validation(_predict_with(w), X, y, X, y)
        assert "外插验证" in rep.format()


class TestVirtualTestPoint:
    def test_linear_data_passes_all_ratios(self):
        # 线性数据：各调校比例下 k 折达标占比应远超 20%
        g = torch.Generator().manual_seed(3)
        W = torch.randn(4, 2, generator=g)
        X = torch.rand(300, 4, generator=g)
        y = X @ W + 1.0

        def fit_predict(Xtr, ytr, Xva):
            return _predict_with(_lstsq_fit(Xtr, ytr))(Xva)

        rep = virtual_test_point_validation(
            fit_predict, X, y, ratios=(0.8, 0.6, 0.4), n_folds=5
        )
        assert isinstance(rep, VirtualTestReport)
        assert rep.all_passed
        assert all(r.mean_pass_fraction > 0.2 for r in rep.results)
        assert [r.ratio for r in rep.results] == [0.8, 0.6, 0.4]

    def test_pure_noise_fails(self):
        # 纯噪声标签：无法预测，达标占比应低 → 不通过
        g = torch.Generator().manual_seed(4)
        X = torch.rand(200, 3, generator=g)
        y = torch.randn(200, 2, generator=g) * 5

        def fit_predict(Xtr, ytr, Xva):
            return _predict_with(_lstsq_fit(Xtr, ytr))(Xva)

        rep = virtual_test_point_validation(
            fit_predict, X, y, ratios=(0.8,), n_folds=5, err_threshold=0.03
        )
        assert not rep.all_passed

    def test_report_format(self):
        g = torch.Generator().manual_seed(5)
        X = torch.rand(120, 2, generator=g)
        y = X @ torch.randn(2, 1, generator=g) + 0.5

        def fit_predict(Xtr, ytr, Xva):
            return _predict_with(_lstsq_fit(Xtr, ytr))(Xva)

        rep = virtual_test_point_validation(fit_predict, X, y, ratios=(0.8,), n_folds=3)
        s = rep.format()
        assert "虚拟试验点" in s and "调校 80%" in s
