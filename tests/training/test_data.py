# tests/training/test_data.py
"""MockLoader 稳态合成数据单元测试"""

import torch

from dsnnml.training.data import (
    _RANGES,
    INPUT_VARIABLES,
    OUTPUT_VARIABLES,
    MockDataConfig,
    TransientDataConfig,
    _first_order_lag,
    _steady_outputs,
    make_mock_dataset,
    make_mock_loaders,
    make_transient_dataset,
    make_transient_loaders,
)


class TestShapes:
    def test_dataset_shape(self):
        cfg = MockDataConfig(n_samples=100, seq_len=16)
        X, Y = make_mock_dataset(cfg)
        assert X.shape == (100, 16, 7)
        assert Y.shape == (100, 16, 3)
        assert X.dtype == torch.float32
        assert Y.dtype == torch.float32

    def test_variable_names_match_dims(self):
        assert len(INPUT_VARIABLES) == 7
        assert len(OUTPUT_VARIABLES) == 3


class TestDeterminism:
    def test_same_seed_same_data(self):
        cfg = MockDataConfig(n_samples=50, seq_len=8, seed=123)
        X1, Y1 = make_mock_dataset(cfg)
        X2, Y2 = make_mock_dataset(cfg)
        assert torch.equal(X1, X2)
        assert torch.equal(Y1, Y2)

    def test_different_seed_different_data(self):
        a = make_mock_dataset(MockDataConfig(n_samples=50, seed=1))[0]
        b = make_mock_dataset(MockDataConfig(n_samples=50, seed=2))[0]
        assert not torch.equal(a, b)


class TestPhysics:
    def test_inputs_within_ranges(self):
        cfg = MockDataConfig(n_samples=200, seq_len=16)
        X, _ = make_mock_dataset(cfg)
        for i, name in enumerate(INPUT_VARIABLES):
            lo, hi = _RANGES[name]
            assert X[..., i].min() >= lo - 1e-3, f"{name} 越下界"
            assert X[..., i].max() <= hi + 1e-3, f"{name} 越上界"

    def test_t4_greater_than_t3(self):
        # 物理边界：涡轮前温度 T4 必须高于压气机出口温度 T3
        cfg = MockDataConfig(n_samples=200, seq_len=16, noise=0.0)
        X, Y = make_mock_dataset(cfg)
        t3 = X[..., INPUT_VARIABLES.index("T3")]
        t4 = Y[..., OUTPUT_VARIABLES.index("T4")]
        assert torch.all(t4 > t3), "存在 T4 <= T3 的非物理样本"

    def test_sfc_equals_wf_over_f_no_noise(self):
        # 无噪声时 SFC = Wf / F 应严格成立
        x = torch.tensor([[8000.0, 12500.0, 1.5, 1.75e6, 750.0, 7.5e4, 260.0]])
        y = _steady_outputs(x)
        f, sfc = y[0, 0], y[0, 1]
        wf = x[0, 2]
        assert torch.isclose(sfc, wf / f, rtol=1e-5)

    def test_positive_outputs(self):
        cfg = MockDataConfig(n_samples=200, seq_len=16, noise=0.0)
        _, Y = make_mock_dataset(cfg)
        assert torch.all(Y > 0), "存在非正的输出"


class TestLoaders:
    def test_temporal_split_no_overlap(self):
        # 切分按样本顺序，三段不重叠且覆盖全部
        cfg = MockDataConfig(n_samples=1000, seq_len=8, batch_size=64)
        train, val, test = make_mock_loaders(cfg)
        n_train = len(train.dataset)
        n_val = len(val.dataset)
        n_test = len(test.dataset)
        assert n_train == 700
        assert n_val == 150
        assert n_test == 150
        assert n_train + n_val + n_test == 1000

    def test_train_shuffled_eval_not(self):
        cfg = MockDataConfig(n_samples=200, seq_len=8, batch_size=32)
        train, val, test = make_mock_loaders(cfg)
        # train 洗牌，val/test 不洗（DataLoader.sampler 类型判定）
        from torch.utils.data import RandomSampler, SequentialSampler

        assert isinstance(train.sampler, RandomSampler)
        assert isinstance(val.sampler, SequentialSampler)
        assert isinstance(test.sampler, SequentialSampler)

    def test_batch_iterates(self):
        cfg = MockDataConfig(n_samples=128, seq_len=8, batch_size=32)
        train, _, _ = make_mock_loaders(cfg)
        x, y = next(iter(train))
        assert x.shape[1:] == (8, 7)
        assert y.shape[1:] == (8, 3)
        assert x.shape[0] == y.shape[0]


class TestTransientShapes:
    def test_dataset_shape(self):
        cfg = TransientDataConfig(n_samples=64, seq_len=32)
        X, Y = make_transient_dataset(cfg)
        assert X.shape == (64, 32, 7)
        assert Y.shape == (64, 32, 3)

    def test_same_seed_deterministic(self):
        cfg = TransientDataConfig(n_samples=40, seq_len=16, seed=11)
        X1, Y1 = make_transient_dataset(cfg)
        X2, Y2 = make_transient_dataset(cfg)
        assert torch.equal(X1, X2) and torch.equal(Y1, Y2)

    def test_loaders_temporal_split(self):
        cfg = TransientDataConfig(n_samples=1000, seq_len=16, batch_size=64)
        train, val, test = make_transient_loaders(cfg)
        assert len(train.dataset) == 700
        assert len(val.dataset) == 150
        assert len(test.dataset) == 150


class TestTransientDynamics:
    def test_inputs_step_within_sequence(self):
        # 阶跃工况：序列内输入应出现明显跳变（段间），而非稳态的微小波动
        cfg = TransientDataConfig(n_samples=50, seq_len=64, n_segments=4, fluctuation=0.0)
        X, _ = make_transient_dataset(cfg)
        # 逐步差分的最大跳变应远大于段内（无波动时段内为 0）
        step_diff = (X[:, 1:, :] - X[:, :-1, :]).abs().max()
        assert step_diff > 0, "未观察到阶跃"

    def test_lag_relaxes_toward_equilibrium(self):
        # 单一阶跃后，输出与平衡值的偏差应随时间单调缩小（一阶弛豫特征）
        # 构造：前半段平衡值 0，后半段平衡值 1，τ=5
        T = 40
        y_eq = torch.zeros(1, T, 1)
        y_eq[:, T // 2 :, :] = 1.0
        tau = torch.tensor([5.0])
        y = _first_order_lag(y_eq, tau)
        # 阶跃后误差序列
        err = (y_eq - y)[0, T // 2 :, 0].abs()
        # 误差应逐步衰减（弛豫），且不会瞬间归零（有惯性）
        assert err[0] > err[-1], "弛豫未衰减"
        assert err[0] > 0.5, "首步不应立即到达平衡（应体现惯性）"
        assert torch.all(err[1:] <= err[:-1] + 1e-6), "误差非单调衰减"

    def test_tau_zero_limit_is_static(self):
        # τ→0 极限：α→1，输出立即等于平衡值（退化为无记忆稳态）
        y_eq = torch.randn(2, 10, 3)
        tau = torch.full((3,), 1e-6)
        y = _first_order_lag(y_eq, tau)
        assert torch.allclose(y, y_eq, atol=1e-4)

    def test_slow_output_lags_more_than_fast(self):
        # 慢 τ（T4）的弛豫误差应大于快 τ（F）：体现各输出惯性差异
        cfg = TransientDataConfig(
            n_samples=200, seq_len=64, noise=0.0,
            tau_steps={"F": 2.0, "SFC": 4.0, "T4": 15.0},
        )
        X, Y = make_transient_dataset(cfg)
        y_eq = _steady_outputs(X)
        # 各输出相对自身量纲的归一化滞后误差
        rel_lag = (Y - y_eq).abs().mean(dim=(0, 1)) / y_eq.std(dim=(0, 1))
        f_idx = OUTPUT_VARIABLES.index("F")
        t4_idx = OUTPUT_VARIABLES.index("T4")
        assert rel_lag[t4_idx] > rel_lag[f_idx], "慢惯性输出滞后未更大"
