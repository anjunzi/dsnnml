# tests/export/test_compat_check.py
"""ONNX 多 opset 兼容性自检单测（方案 5.4.2.4）。"""

import pytest
import torch
import torch.nn as nn

from dsnnml.export.compat_check import CompatReport, check_opset_compatibility


class _SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def forward(self, x):
        return self.net(x)


class TestCompat:
    def test_all_opsets_pass(self, tmp_path):
        pytest.importorskip("onnxruntime")
        import onnx  # noqa: F401
        m = _SmallNet().eval()
        rep = check_opset_compatibility(
            m, (torch.randn(1, 4),),
            opsets=(15, 16, 17, 18),
            input_names=["x"], output_names=["y"],
            tmp_dir=str(tmp_path),
        )
        assert isinstance(rep, CompatReport)
        assert rep.all_passed
        assert len(rep.results) == 4
        for r in rep.results:
            assert r.exported and r.checker_ok
            assert r.max_diff < 1e-4

    def test_report_format(self, tmp_path):
        pytest.importorskip("onnxruntime")
        m = _SmallNet().eval()
        rep = check_opset_compatibility(m, (torch.randn(1, 4),),
                                        opsets=(17, 18), tmp_dir=str(tmp_path))
        s = rep.format()
        assert "opset 兼容矩阵" in s and "opset17" in s

    def test_single_opset_consistency(self, tmp_path):
        pytest.importorskip("onnxruntime")
        m = _SmallNet().eval()
        rep = check_opset_compatibility(m, (torch.randn(1, 4),),
                                        opsets=(18,), tmp_dir=str(tmp_path))
        assert rep.results[0].opset == 18
        assert rep.results[0].passed
