# tests/training/test_hpo.py
"""超参搜索单测（方案 5.3.1.3：自动搜索 + 多目标帕累托）。"""


import pytest

from dsnnml.training.hpo import HPOResult, optimize


class TestSingleObjective:
    def test_finds_minimum(self):
        # 最小化 (x−0.3)²，随机搜索应逼近 x≈0.3
        res = optimize(
            lambda p: (p["x"] - 0.3) ** 2,
            {"x": ("float", 0.0, 1.0)},
            n_trials=200, directions=["minimize"], seed=0,
        )
        assert isinstance(res, HPOResult)
        assert res.best_value < 0.01
        assert abs(res.best_params["x"] - 0.3) < 0.1

    def test_maximize(self):
        res = optimize(
            lambda p: -(p["x"] - 0.7) ** 2,
            {"x": ("float", 0.0, 1.0)},
            n_trials=200, directions=["maximize"], seed=1,
        )
        assert res.best_value > -0.01
        assert abs(res.best_params["x"] - 0.7) < 0.1

    def test_log_scale_sampling(self):
        # 对数尺度 lr 应能取到很小的值
        res = optimize(
            lambda p: p["lr"],
            {"lr": ("float", 1e-5, 1e-1, {"log": True})},
            n_trials=100, directions=["minimize"], seed=2,
        )
        assert res.best_value < 1e-3

    def test_int_and_categorical(self):
        res = optimize(
            lambda p: abs(p["n"] - 5) + (0 if p["act"] == "relu" else 10),
            {"n": ("int", 1, 10), "act": ("categorical", ["relu", "tanh"])},
            n_trials=150, directions=["minimize"], seed=3,
        )
        assert res.best_params["act"] == "relu"
        assert res.best_params["n"] == 5


class TestMultiObjective:
    def test_pareto_front_nonempty_and_nondominated(self):
        # 两目标权衡：obj1=x↓, obj2=(1−x)↓ —— 全程权衡，前沿应含多解
        res = optimize(
            lambda p: (p["x"], 1.0 - p["x"]),
            {"x": ("float", 0.0, 1.0)},
            n_trials=100, directions=["minimize", "minimize"], seed=0,
        )
        assert len(res.pareto_front) > 5
        # 前沿内任意两点互不支配
        from dsnnml.training.hpo import _dominates
        for a in res.pareto_front:
            for b in res.pareto_front:
                if a is not b:
                    assert not _dominates(a.values, b.values, res.directions)

    def test_pareto_excludes_dominated(self):
        # obj1=x↓, obj2=x↓（同向）→ 前沿应只剩最小 x 附近的点（其余被支配）
        res = optimize(
            lambda p: (p["x"], p["x"]),
            {"x": ("float", 0.0, 1.0)},
            n_trials=80, directions=["minimize", "minimize"], seed=1,
        )
        # 前沿应远小于总试验数（大量被支配）
        assert len(res.pareto_front) < len(res.trials)
        best_x = min(t.values[0] for t in res.trials)
        assert all(abs(t.values[0] - best_x) < 1e-9 for t in res.pareto_front)

    def test_format_text(self):
        res = optimize(
            lambda p: (p["x"], 1 - p["x"]),
            {"x": ("float", 0.0, 1.0)},
            n_trials=20, directions=["minimize", "minimize"],
        )
        assert "帕累托前沿" in res.format()


class TestOptunaBackend:
    def test_optuna_if_available(self):
        pytest.importorskip("optuna")
        res = optimize(
            lambda p: (p["x"] - 0.4) ** 2,
            {"x": ("float", 0.0, 1.0)},
            n_trials=40, directions=["minimize"], sampler="optuna", seed=0,
        )
        assert res.best_value < 0.02


class TestValidation:
    def test_unknown_param_type_raises(self):
        with pytest.raises(ValueError, match="未知超参类型"):
            optimize(lambda p: p["x"], {"x": ("weird", 0, 1)}, n_trials=1)
