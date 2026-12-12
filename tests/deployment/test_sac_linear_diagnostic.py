import pytest

from scripts.diagnose_sac_linear import action_effect


@pytest.mark.parametrize(("state", "action", "expected"), [
    (1., -.5, ("opposes", False)), (-1., .5, ("opposes", False)),
    (1., .5, ("reinforces", True)), (0., .5, ("neutral", True)),
    (.02, -1., ("opposes", True)), (.5, 0., ("neutral", False)),
])
def test_action_direction_does_not_confuse_overcorrection_with_reinforcement(state, action, expected):
    assert action_effect(state, action, .95, .15) == expected
