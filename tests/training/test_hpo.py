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

    def test_real_backend_preserves_mixed_directions_and_parameter_ownership(self):
        pytest.importorskip("optuna")
        directions = ["minimize", "maximize"]
        space = {"x": ("int", 1, 5), "scale": ("float", 0.01, 1, {"log": True}),
                 "activation": ("categorical", ["relu", "tanh"])}

        def objective(params):
            value = params["x"] + params["scale"]
            params["x"] = 999
            directions[:] = ["maximize", "minimize"]
            return value, value

        result = optimize(objective, space, sampler="optuna", n_trials=12,
                          directions=directions, seed=7)
        assert result.directions == ["minimize", "maximize"]
        assert result.best_params is None and result.best_value is None
        assert len(result.trials) == len(result.pareto_front) == 12
        for trial in result.trials:
            assert 1 <= trial.params["x"] <= 5
            assert 0.01 <= trial.params["scale"] <= 1
            assert trial.params["activation"] in ("relu", "tanh")
            value = trial.params["x"] + trial.params["scale"]
            assert trial.values == (value, value)

    @pytest.mark.parametrize("out", [(1,), (float("nan"), 1), (True, 1)])
    def test_real_backend_rejects_invalid_evidence_without_next_trial(self, out):
        pytest.importorskip("optuna")
        calls = []

        def objective(params):
            calls.append(params)
            return out

        with pytest.raises(ValueError, match="objective values"):
            optimize(objective, {"x": ("int", 1, 2)}, sampler="optuna",
                     directions=["minimize", "maximize"], n_trials=3)
        assert len(calls) == 1

    @pytest.mark.parametrize("stop", ["timeout", "cancel"])
    def test_real_backend_propagates_budget_failure_without_next_trial(self, monkeypatch, stop):
        pytest.importorskip("optuna")
        import dsnnml.training.hpo as module

        clock, calls = [0.], []
        monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])

        class Token:
            def raise_if_requested(self, point):
                assert point == "hpo_objective_boundary"
                if stop == "cancel" and calls:
                    raise RuntimeError("test cancellation")

        def objective(params):
            calls.append(params)
            if stop == "timeout":
                clock[0] = 2.
            return 0.

        error, message = ((TimeoutError, "cooperative") if stop == "timeout"
                          else (RuntimeError, "test cancellation"))
        with pytest.raises(error, match=message):
            optimize(objective, {"x": ("int", 1, 2)}, sampler="optuna",
                     n_trials=3, timeout_seconds=1, cancellation_token=Token())
        assert len(calls) == 1


class TestValidation:
    @pytest.mark.parametrize("sampler", ["random", "optuna"])
    @pytest.mark.parametrize("space", [
        {}, [], {" ": ("float", 0, 1)}, {"x": ()}, {"x": ("float", 2, 1)},
        {"x": ("float", 0, 1, {"log": True})}, {"x": ("float", 1, 2, {"log": "yes"})},
        {"x": ("float", 0, float("inf"))}, {"x": ("int", True, 2)}, {"x": ("int", 0., 2)},
        {"x": ("categorical", [])}, {"x": ("categorical", [1, 1.])},
        {"x": ("categorical", [[1]])}, {"x": ("unknown", [1])},
    ])
    def test_shared_space_rejected_before_backend_or_objective(self, sampler, space, monkeypatch):
        import dsnnml.training.hpo as module
        def forbidden(*args, **kwargs):
            pytest.fail("invalid search reached backend/objective")
        monkeypatch.setattr(module, "_optimize_optuna", forbidden)
        with pytest.raises(ValueError):
            optimize(forbidden, space, sampler=sampler, n_trials=1)

    @pytest.mark.parametrize("seed", [True, -1, 2**32, 1.5])
    def test_seed_rejected_before_objective(self, seed):
        with pytest.raises(ValueError, match="seed"):
            optimize(lambda _: pytest.fail("invalid seed executed objective"),
                     {"x": ("float", 0, 1)}, seed=seed)

    def test_objective_cannot_rewrite_trial_parameters_or_later_space(self):
        space = {"x": ("categorical", [1, 2])}
        def objective(params):
            value = params["x"]
            params["x"] = 999
            space["x"][1][:] = [777]
            return value
        result = optimize(objective, space, n_trials=3)
        assert all(trial.params["x"] in (1, 2) and trial.values == (trial.params["x"],)
                   for trial in result.trials)

    @pytest.mark.parametrize("kwargs", [
        {"n_trials": 0}, {"n_trials": True}, {"n_trials": 1.5},
        {"directions": []}, {"directions": "minimize"},
        {"directions": ["min"]}, {"sampler": "typo"},
    ])
    def test_invalid_configuration_never_calls_objective(self, kwargs):
        def forbidden(params):
            pytest.fail("invalid configuration executed objective")
        with pytest.raises(ValueError):
            optimize(forbidden, {"x": ("float", 0, 1)}, **kwargs)

    @pytest.mark.parametrize("out", [
        (1,), (1, 2, 3), (float("nan"), 1), (1, float("inf")),
        (True, 1), ("1", 2), (None, 1),
    ])
    def test_invalid_multiobjective_evidence_stops_search(self, out):
        calls = []
        def objective(params):
            calls.append(params)
            return out
        with pytest.raises(ValueError, match="objective values"):
            optimize(objective, {"x": ("float", 0, 1)}, n_trials=2,
                     directions=["minimize", "maximize"])
        assert len(calls) == 1

    def test_mixed_directions_preserve_tradeoff_and_owned_directions(self):
        directions = ["minimize", "maximize"]
        result = optimize(lambda p: (p["x"], p["x"]),
                          {"x": ("float", 0, 1)}, n_trials=3,
                          directions=directions)
        directions[0] = "maximize"
        assert result.directions == ["minimize", "maximize"]
        assert len(result.pareto_front) == 3

    def test_unknown_param_type_raises(self):
        with pytest.raises(ValueError, match="未知超参类型"):
            optimize(lambda p: p["x"], {"x": ("weird", 0, 1)}, n_trials=1)
