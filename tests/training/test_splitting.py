# tests/training/test_splitting.py
"""分层抽样切分单测（功能拆分 1.2：稳态工况点分布保持切分）。"""

import pytest
import torch

from dsnnml.training.splitting import SplitIndices, bin_labels, stratified_split


class TestStratifiedSplit:
    def test_partition_complete_and_disjoint(self):
        labels = torch.randint(0, 4, (200,))
        s = stratified_split(labels, (0.7, 0.15, 0.15), seed=0)
        assert isinstance(s, SplitIndices)
        allidx = torch.cat([s.train, s.val, s.test])
        assert allidx.numel() == 200
        assert allidx.unique().numel() == 200            # 无重叠、无遗漏

    def test_per_stratum_ratio_preserved(self):
        # 各层在 train 中占比 ≈ 全局层占比（分布保持）
        labels = torch.cat([torch.zeros(300), torch.ones(100), torch.full((50,), 2)]).long()
        s = stratified_split(labels, (0.6, 0.2, 0.2), seed=1)
        for lab, n_total in [(0, 300), (1, 100), (2, 50)]:
            n_tr = (labels[s.train] == lab).sum().item()
            assert n_tr == pytest.approx(0.6 * n_total, abs=2)

    def test_small_stratum_present_in_train(self):
        # 只有 5 个样本的小层：随机切分可能整层漏掉，分层抽样必进 train
        labels = torch.cat([torch.zeros(500), torch.full((5,), 9)]).long()
        s = stratified_split(labels, (0.7, 0.15, 0.15), seed=2)
        assert (labels[s.train] == 9).sum().item() >= 3

    def test_bad_ratios_raise(self):
        with pytest.raises(ValueError, match="ratios"):
            stratified_split(torch.zeros(10).long(), (0.5, 0.2, 0.2))

    def test_deterministic_with_seed(self):
        labels = torch.randint(0, 3, (100,))
        a = stratified_split(labels, seed=42)
        b = stratified_split(labels, seed=42)
        assert torch.equal(a.train, b.train)


class TestBinLabels:
    def test_bins_continuous_variable(self):
        v = torch.linspace(0, 1, 100)
        lab = bin_labels(v, n_bins=5)
        assert lab.min() == 0 and lab.max() == 4
        assert lab.unique().numel() == 5

    def test_constant_variable_single_bin(self):
        lab = bin_labels(torch.full((20,), 3.0), n_bins=5)
        assert (lab == 0).all()
