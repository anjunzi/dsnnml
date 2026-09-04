# tests/training/test_cleaning.py
"""数据清洗单测（方案表5-9：3σ/IQR/Grubbs 异常检测 + 缺失处理）。"""

import math

import pytest
import torch

from dsnnml.training.cleaning import CleanConfig, CleanReport, DataCleaner


def _clean_signal(T=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 4 * math.pi, T)
    return torch.sin(t) + 0.05 * torch.randn(T, generator=g)


class TestOutlierDetection:
    def test_3sigma_flags_spike(self):
        x = _clean_signal()
        x[50] = 20.0                              # 强离群
        cl = DataCleaner(CleanConfig(outlier_method="3sigma"))
        mask = cl.detect_outliers(x)
        assert mask[50].item()
        assert mask.sum().item() < 5              # 不大面积误报

    def test_iqr_flags_spike(self):
        x = _clean_signal()
        x[30] = -15.0
        cl = DataCleaner(CleanConfig(outlier_method="iqr"))
        assert cl.detect_outliers(x)[30].item()

    def test_grubbs_flags_single_outlier(self):
        x = _clean_signal()
        x[100] = 12.0
        cl = DataCleaner(CleanConfig(outlier_method="grubbs"))
        mask = cl.detect_outliers(x)
        assert mask[100].item()

    def test_grubbs_no_false_positive_on_clean(self):
        x = _clean_signal(seed=3)                 # 无离群
        cl = DataCleaner(CleanConfig(outlier_method="grubbs", grubbs_alpha=0.01))
        assert cl.detect_outliers(x).sum().item() == 0

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="outlier_method"):
            DataCleaner(CleanConfig(outlier_method="zzz"))


class TestMissingHandling:
    def test_interpolate_fills_nan(self):
        x = _clean_signal()
        x[10:15] = float("nan")
        cl = DataCleaner(CleanConfig(missing_action="interpolate"))
        out, rep = cl.clean(x)
        assert not torch.isnan(out).any()
        assert rep.n_missing == 5

    def test_mean_fill(self):
        x = torch.tensor([1.0, 2.0, float("nan"), 4.0])
        cl = DataCleaner(CleanConfig(missing_action="mean", outlier_method="iqr"))
        out, _ = cl.clean(x)
        assert not torch.isnan(out).any()
        assert out[2].item() == pytest.approx(7.0 / 3, abs=1e-5)

    def test_ffill(self):
        x = torch.tensor([1.0, float("nan"), float("nan"), 5.0])
        cl = DataCleaner(CleanConfig(missing_action="ffill", outlier_method="iqr"))
        out, _ = cl.clean(x)
        assert out[1].item() == pytest.approx(1.0)
        assert out[2].item() == pytest.approx(1.0)


class TestCleanEndToEnd:
    def test_removes_outliers_and_missing(self):
        x = _clean_signal()
        x[20] = 30.0
        x[60:63] = float("nan")
        cl = DataCleaner(CleanConfig(outlier_method="3sigma", outlier_action="interpolate"))
        out, rep = cl.clean(x)
        assert not torch.isnan(out).any()
        assert rep.n_missing == 3
        assert rep.n_outliers >= 1
        assert abs(out[20].item()) < 2.0          # 离群被插值替换为合理值

    def test_clip_action_bounds(self):
        x = _clean_signal()
        x[40] = 50.0
        cl = DataCleaner(CleanConfig(outlier_method="3sigma", outlier_action="clip"))
        out, _ = cl.clean(x)
        assert out[40].item() < 50.0              # 被截断

    def test_multichannel(self):
        X = torch.stack([_clean_signal(seed=0), _clean_signal(seed=1)], dim=1)
        X[10, 0] = 25.0
        X[80, 1] = float("nan")
        cl = DataCleaner(CleanConfig(outlier_method="iqr"))
        out, rep = cl.clean(X)
        assert out.shape == (200, 2)
        assert rep.n_cols == 2
        assert not torch.isnan(out).any()

    def test_report_fields(self):
        x = _clean_signal()
        out, rep = DataCleaner().clean(x)
        assert isinstance(rep, CleanReport)
        assert rep.n_rows == 200 and rep.n_cols == 1
        assert rep.outlier_method == "3sigma"
