import math

import numpy as np
import pytest

from scripts.run_sac_linear_benchmark import PARAMETERS, environment, feedback_gains, rollouts


def test_environment_splits_are_disjoint_and_zero_control_matches_analytic_cost():
    env = environment()
    splits = [{tuple(row) for row in env[k + "_initial_states"]} for k in ("train", "validation", "test")]
    assert list(map(len, splits)) == [8, 6, 10]
    assert len(set.union(*splits)) == 24
    horizon = PARAMETERS["horizon"]
    result = rollouts(env, "test", horizon, lambda state, _: np.zeros_like(state))
    a = float(env["A"][0, 0])
    assert result["safety_stops"] == 0
    expected = -(env["test_initial_states"].astype(np.float64) ** 2).mean() * sum(a ** (2 * k) for k in range(horizon))
    assert math.isclose(result["mean_return"], expected, rel_tol=1e-6)


def test_two_step_gain_and_action_saturation():
    assert feedback_gains(.95, .15, 2) == pytest.approx([.95 * .15 / (.05 + .15**2), 0])
    env = environment()
    result = rollouts(env, "test", 2, lambda state, step: np.clip(-feedback_gains(.95, .15, 2)[step] * state, -1., 1.))
    assert len(result["rows"]) == 10
    assert all(item["steps"] == 2 and not item["safety_stop"] for item in result["rows"])


def test_rollout_uses_service_action_gate():
    with pytest.raises(ValueError, match="action must be finite"):
        rollouts(environment(), "test", 2, lambda state, _: np.full_like(state, 1.5))
