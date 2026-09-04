# tests/models/test_lstm_blackbox.py
"""LSTMBlackbox 单元测试"""

import pytest
import torch

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig


@pytest.fixture
def base_config() -> LSTMBlackboxConfig:
    return LSTMBlackboxConfig(
        input_dim=7,
        output_dim=3,
        hidden_dims=[32, 32, 16],   # 测试用小模型
        seq_len=20,
        dropout=0.0,
        input_mean=[0.0] * 7,
        input_std=[1.0] * 7,
        output_mean=[0.0] * 3,
        output_std=[1.0] * 3,
    )


@pytest.fixture
def model(base_config) -> LSTMBlackbox:
    return LSTMBlackbox(base_config).eval()


class TestForward:
    def test_output_shape_3d(self, model, base_config):
        x = torch.randn(4, base_config.seq_len, base_config.input_dim)
        y = model(x)
        assert y.shape == (4, base_config.seq_len, base_config.output_dim)

    def test_output_shape_last_step(self, model, base_config):
        x = torch.randn(4, base_config.seq_len, base_config.input_dim)
        y = model(x)
        y_last = y[:, -1, :]
        assert y_last.shape == (4, base_config.output_dim)

    def test_no_nan_in_output(self, model, base_config):
        x = torch.randn(8, base_config.seq_len, base_config.input_dim)
        y = model(x)
        assert not torch.isnan(y).any(), "输出中存在 NaN"

    def test_deterministic_in_eval(self, model, base_config):
        x = torch.randn(2, base_config.seq_len, base_config.input_dim)
        with torch.no_grad():
            y1 = model(x)
            y2 = model(x)
        assert torch.allclose(y1, y2), "eval 模式下输出应完全一致"


class TestNormalization:
    def test_normalization_applied(self):
        config = LSTMBlackboxConfig(
            input_dim=3, output_dim=2,
            hidden_dims=[8], seq_len=5, dropout=0.0,
            input_mean=[1.0, 2.0, 3.0],
            input_std=[0.5, 0.5, 0.5],
            output_mean=[10.0, 20.0],
            output_std=[2.0, 4.0],
        )
        m = LSTMBlackbox(config).eval()
        assert torch.allclose(m.input_mean, torch.tensor([1.0, 2.0, 3.0]))  # type: ignore
        assert torch.allclose(m.input_std, torch.tensor([0.5, 0.5, 0.5]))   # type: ignore

    def test_no_normalization_without_stats(self):
        config = LSTMBlackboxConfig(input_dim=3, output_dim=2, hidden_dims=[8], seq_len=5)
        m = LSTMBlackbox(config).eval()
        assert torch.allclose(m.input_mean, torch.zeros(3))  # type: ignore
        assert torch.allclose(m.input_std, torch.ones(3))    # type: ignore


class TestInferenceMode:
    def test_init_state_shape(self, model, base_config):
        state = model.init_inference_state(torch.device("cpu"))
        assert len(state.h) == len(base_config.hidden_dims)
        assert len(state.c) == len(base_config.hidden_dims)
        for i, dim in enumerate(base_config.hidden_dims):
            assert state.h[i].shape == (1, 1, dim)
            assert state.c[i].shape == (1, 1, dim)

    def test_step_output_shape(self, model, base_config):
        state = model.init_inference_state(torch.device("cpu"))
        x_t = torch.randn(1, base_config.input_dim)
        with torch.no_grad():
            y_t, new_state = model.step(x_t, state)
        assert y_t.shape == (1, base_config.output_dim)
        assert len(new_state.h) == len(base_config.hidden_dims)

    def test_state_changes_after_step(self, model, base_config):
        state = model.init_inference_state(torch.device("cpu"))
        x_t = torch.randn(1, base_config.input_dim)
        with torch.no_grad():
            _, new_state = model.step(x_t, state)
        # 状态不应全零（应该有变化）
        for i in range(len(base_config.hidden_dims)):
            assert not torch.allclose(new_state.h[i], state.h[i]), \
                f"第 {i} 层 h 在 step 后未改变"

    def test_sequential_steps_no_nan(self, model, base_config):
        state = model.init_inference_state(torch.device("cpu"))
        with torch.no_grad():
            for step in range(50):
                x_t = torch.randn(1, base_config.input_dim)
                y_t, state = model.step(x_t, state)
                assert not torch.isnan(y_t).any(), f"step {step} 输出 NaN"

    def test_forward_step_consistency(self, model, base_config):
        """
        验证：对同一序列，forward 最后一步的输出应接近
        step-by-step 的最后一步输出（不要求完全一致，
        因为 dropout 置 0 后还有算子顺序差异）
        """
        seq_len = 10
        x = torch.randn(1, seq_len, base_config.input_dim)

        # forward
        with torch.no_grad():
            y_forward = model(x)[:, -1, :]

        # step-by-step
        state = model.init_inference_state(torch.device("cpu"))
        with torch.no_grad():
            for t in range(seq_len):
                y_step, state = model.step(x[:, t, :], state)

        # 两者应在合理误差内（不要求完全一致，因为批处理 vs 单步可能有浮点差异）
        diff = (y_forward - y_step).abs().max().item()
        assert diff < 0.1, f"forward 和 step-by-step 差异过大: {diff:.4f}"


class TestNormalizationStats:
    def test_compute_stats(self, model, base_config):
        x = torch.randn(100, base_config.seq_len, base_config.input_dim) * 10 + 5
        y = torch.randn(100, base_config.seq_len, base_config.output_dim) * 2 + 1
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y), batch_size=32
        )
        stats = model.compute_normalization_stats(loader)
        assert "input_mean" in stats
        assert "input_std" in stats
        assert len(stats["input_mean"]) == base_config.input_dim
        assert len(stats["output_std"]) == base_config.output_dim
        # 标准差应为正数
        for s in stats["input_std"]:
            assert s > 0


class TestAttention:
    def test_enable_attention(self, base_config):
        m = LSTMBlackbox(base_config).eval()
        assert m.attention is None
        m.enable_attention()
        assert m.attention is not None

    def test_forward_with_attention(self, base_config):
        m = LSTMBlackbox(base_config).eval()
        m.enable_attention()
        x = torch.randn(2, base_config.seq_len, base_config.input_dim)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (2, base_config.seq_len, base_config.output_dim)
        assert not torch.isnan(y).any()
