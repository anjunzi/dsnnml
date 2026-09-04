# tests/training/test_features.py
"""特征参数标记单测（方案表5-9：无量纲数/相似律）。"""


import pytest
import torch

from dsnnml.training.features import FeatureConfig, FeatureMarker


class TestSimilarity:
    def test_corrected_speed_at_ref_is_identity(self):
        fm = FeatureMarker()                          # T_ref=288.15
        N = torch.tensor([10000.0, 12000.0])
        T = torch.full((2,), 288.15)
        assert torch.allclose(fm.corrected_speed(N, T), N, atol=1e-3)

    def test_corrected_speed_scales_with_sqrt_T(self):
        fm = FeatureMarker()
        N = torch.tensor([10000.0])
        T = torch.tensor([288.15 * 4])                # √4=2 → N_corr=N/2
        assert fm.corrected_speed(N, T).item() == pytest.approx(5000.0, abs=1.0)

    def test_corrected_flow_at_ref_is_identity(self):
        fm = FeatureMarker()
        W = torch.tensor([50.0])
        T = torch.tensor([288.15])
        P = torch.tensor([101325.0])
        assert fm.corrected_flow(W, T, P).item() == pytest.approx(50.0, abs=1e-2)

    def test_corrected_flow_formula(self):
        fm = FeatureMarker()
        W, T, P = torch.tensor([50.0]), torch.tensor([288.15 * 4]), torch.tensor([101325.0 * 2])
        # 50 * √4 / 2 = 50*2/2 = 50
        assert fm.corrected_flow(W, T, P).item() == pytest.approx(50.0, abs=1e-2)

    def test_ratio_and_reduced(self):
        fm = FeatureMarker()
        assert fm.ratio(torch.tensor([6.0]), torch.tensor([2.0])).item() == pytest.approx(3.0)
        assert fm.reduced(torch.tensor([202650.0]), fm.config.p_ref).item() == pytest.approx(2.0, abs=1e-3)


class TestMark:
    def test_recipes_append_features(self):
        fm = FeatureMarker()
        data = {
            "N1": torch.tensor([10000.0, 11000.0]),
            "T_inlet": torch.full((2,), 288.15 * 4),
            "Wf": torch.tensor([1.0, 1.2]),
            "P3": torch.tensor([5e5, 6e5]),
            "P_inlet": torch.tensor([1e5, 1e5]),
        }
        recipes = [
            {"name": "N1_corr", "type": "corrected_speed", "N": "N1", "T": "T_inlet"},
            {"name": "PR", "type": "ratio", "a": "P3", "b": "P_inlet"},
            {"name": "P3_red", "type": "reduced_pressure", "x": "P3"},
        ]
        out = fm.mark(data, recipes)
        # 原变量保留
        assert "N1" in out and torch.equal(out["N1"], data["N1"])
        # 新特征
        assert out["N1_corr"][0].item() == pytest.approx(5000.0, abs=1.0)   # /√4
        assert out["PR"][0].item() == pytest.approx(5.0)
        assert out["P3_red"][0].item() == pytest.approx(5e5 / 101325.0, abs=1e-3)   # /P_ref

    def test_batch_time_shapes(self):
        fm = FeatureMarker()
        data = {"N1": torch.rand(4, 10) + 1, "T": torch.rand(4, 10) + 288}
        out = fm.mark(data, [{"name": "N1c", "type": "corrected_speed", "N": "N1", "T": "T"}])
        assert out["N1c"].shape == (4, 10)

    def test_unknown_type_raises(self):
        fm = FeatureMarker()
        with pytest.raises(ValueError, match="未知特征类型"):
            fm.mark({"x": torch.ones(3)}, [{"name": "y", "type": "zzz", "x": "x"}])

    def test_custom_ref_conditions(self):
        fm = FeatureMarker(FeatureConfig(t_ref=300.0, p_ref=1e5))
        assert fm.reduced(torch.tensor([2e5]), fm.config.p_ref).item() == pytest.approx(2.0)
