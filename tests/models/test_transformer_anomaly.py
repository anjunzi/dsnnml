# tests/models/test_transformer_anomaly.py
"""Transformer 异常检测单测（方案 5.3.2.4，多传感器重构式异常检测）。

核心行为：训练于正常序列后，异常分应高度区分正常 vs 注入异常（spike/dropout），AUC 高。
"""

import math

import pytest
import torch

from dsnnml.models.transformer_anomaly import (
    DualPositionalEncoding,
    TransformerAnomalyConfig,
    TransformerAnomalyDetector,
)


def _cfg(n_sensors=3, d_model=32, n_layers=2, n_heads=4):
    return TransformerAnomalyConfig(
        n_sensors=n_sensors, d_model=d_model, n_layers=n_layers,
        n_heads=n_heads, ffn_dim=64, max_len=64, dropout=0.0,
    )


def _normal(n, T=24, n_sensors=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 2 * math.pi, T)
    out = []
    for _ in range(n):
        phases = torch.rand(n_sensors, generator=g) * 2 * math.pi
        freqs = 1 + torch.rand(n_sensors, generator=g)
        seq = torch.stack([torch.sin(f * t + p) for f, p in zip(freqs, phases)], dim=1)
        seq = seq + 0.05 * torch.randn(T, n_sensors, generator=g)
        out.append(seq)
    return torch.stack(out)


def _inject_anomaly(seqs, seed=1):
    g = torch.Generator().manual_seed(seed)
    bad = seqs.clone()
    B, T, C = bad.shape
    for b in range(B):
        ti = torch.randint(2, T - 2, (1,), generator=g).item()
        ci = torch.randint(0, C, (1,), generator=g).item()
        bad[b, ti, ci] += 6.0 * (1 if torch.rand(1, generator=g) > 0.5 else -1)  # 强尖峰
    return bad


def _auc(scores_normal, scores_anom):
    # Mann-Whitney AUC = P(score_anom > score_normal)
    n = scores_normal.numel()
    a = scores_anom.numel()
    wins = (scores_anom.unsqueeze(1) > scores_normal.unsqueeze(0)).float().sum()
    ties = (scores_anom.unsqueeze(1) == scores_normal.unsqueeze(0)).float().sum()
    return float((wins + 0.5 * ties) / (n * a))


class TestForward:
    def test_reconstruction_shape(self):
        m = TransformerAnomalyDetector(_cfg())
        x = torch.randn(4, 24, 3)
        assert m(x).shape == (4, 24, 3)

    def test_anomaly_score_shapes(self):
        m = TransformerAnomalyDetector(_cfg())
        x = torch.randn(5, 24, 3)
        assert m.anomaly_score(x).shape == (5,)
        assert m.anomaly_score(x, per_step=True).shape == (5, 24)

    def test_detect_mask(self):
        m = TransformerAnomalyDetector(_cfg())
        x = torch.randn(6, 24, 3)
        mask = m.detect(x, threshold=0.0)
        assert mask.shape == (6,) and mask.dtype == torch.bool

    def test_heads_must_divide_dmodel(self):
        with pytest.raises(ValueError, match="整除"):
            TransformerAnomalyDetector(_cfg(d_model=30, n_heads=4))

    @pytest.mark.parametrize(
        "name, value",
        [
            ("n_sensors", 0),
            ("d_model", 0),
            ("n_heads", 0),
            ("n_heads", -1),
            ("n_heads", 1.5),
            ("n_heads", True),
            ("n_layers", 0),
            ("ffn_dim", 0),
            ("max_len", 0),
        ],
    )
    def test_invalid_dimensions_rejected_before_model_construction(self, name, value):
        config = _cfg()
        setattr(config, name, value)
        with pytest.raises(ValueError, match=name):
            TransformerAnomalyDetector(config)

    def test_non_finite_dropout_rejected_before_training(self):
        config = _cfg()
        config.dropout = float("nan")
        with pytest.raises(ValueError, match="dropout"):
            TransformerAnomalyDetector(config)


class TestPositionalEncoding:
    @pytest.mark.parametrize("d_model", [1, 3, 15])
    def test_odd_embedding_dimension_preserves_forward_and_backward(self, d_model):
        model = TransformerAnomalyDetector(_cfg(d_model=d_model, n_heads=1))
        x = torch.randn(2, 8, 3, requires_grad=True)

        reconstruction = model(x)
        assert reconstruction.shape == x.shape
        assert torch.isfinite(reconstruction).all()
        reconstruction.square().mean().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

    def test_adds_position_dependent_signal(self):
        pe = DualPositionalEncoding(16, 32)
        x = torch.zeros(1, 10, 16)
        out = pe(x)
        # 不同位置编码不同
        assert not torch.allclose(out[0, 0], out[0, 5])

    def test_shape_preserved(self):
        pe = DualPositionalEncoding(16, 32)
        x = torch.randn(2, 8, 16)
        assert pe(x).shape == (2, 8, 16)


class TestAnomalyDetection:
    def test_high_auc_after_training(self):
        torch.manual_seed(0)
        m = TransformerAnomalyDetector(_cfg())
        train = _normal(80, seed=0)
        opt = torch.optim.Adam(m.parameters(), lr=2e-3)
        m.train()
        for _ in range(150):
            opt.zero_grad()
            loss = (m(train) - train).pow(2).mean()
            loss.backward()
            opt.step()

        m.eval()
        with torch.no_grad():
            normal_test = _normal(40, seed=99)
            anom_test = _inject_anomaly(_normal(40, seed=123))
            s_norm = m.anomaly_score(normal_test)
            s_anom = m.anomaly_score(anom_test)
        auc = _auc(s_norm, s_anom)
        assert auc > 0.9, auc
        # 异常样本均分应明显高于正常
        assert s_anom.mean() > s_norm.mean() * 2
