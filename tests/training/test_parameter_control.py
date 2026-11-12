"""Pure arbitration tests: no learned controller or training qualification."""

import pytest

from dsnnml.training.parameter_control import LearningRateControl


def control(**overrides):
    return LearningRateControl(**dict(dict(epochs=8, warmup=1, interval=2,
        minimum=.001, maximum=.1, current=.01), **overrides))


def decide(state, **overrides):
    return state.decide(**dict(dict(owner="controller", run_status="running",
        completed_epoch=3, proposed_lr=.02), **overrides))


@pytest.mark.parametrize("changes", [{"scheduler": "cosine"}, {"hpo_initializes": True},
    {"handoff": True}, {"minimum": 0}, {"current": float("nan")}, {"epochs": 3},
    {"warmup": True}, {"interval": 0}, {"fallback": "clip"}, {"last_epoch": 2}, {"maximum": 10 ** 1000}])
def test_invalid_control_plan(changes):
    with pytest.raises(ValueError):
        control(**changes)


def test_explicit_handoff_and_immutable_success():
    original = control(hpo_initializes=True, handoff=True)
    updated, outcome = decide(original)
    assert outcome == "accepted" and updated.current == .02 and updated.last_epoch == 3
    assert original.current == .01 and original.last_epoch == 0
    with pytest.raises(ValueError):
        decide(updated)


@pytest.mark.parametrize("status", ["pending", "succeeded", "failed", "canceled", "unknown"])
def test_nonrunning_and_terminal_actions_are_forbidden(status):
    with pytest.raises(ValueError, match="nonrunning"):
        decide(control(), run_status=status)


@pytest.mark.parametrize("epoch", [0, 1, 2, 4, 8, 9, True])
def test_only_scheduled_nonterminal_boundaries(epoch):
    with pytest.raises(ValueError):
        decide(control(), completed_epoch=epoch)


@pytest.mark.parametrize("owner", ["hpo", "scheduler", "manual"])
def test_other_owners_cannot_write(owner):
    with pytest.raises(ValueError, match="ownership"):
        decide(control(), owner=owner)


@pytest.mark.parametrize("bad", [0, 1, float("nan"), float("inf"), True, ".01", 10 ** 1000, -(10 ** 1000)])
@pytest.mark.parametrize("fallback", ["stop", "hold_last"])
def test_invalid_actions_never_clamp_or_modify_rate(bad, fallback):
    state, outcome = decide(control(fallback=fallback), proposed_lr=bad)
    assert state.current == .01 and state.last_epoch == 3 and outcome == fallback
    assert state.stopped is (fallback == "stop")
    if state.stopped:
        with pytest.raises(ValueError):
            decide(state, completed_epoch=5)
    else:
        next_state, outcome = decide(state, completed_epoch=5)
        assert outcome == "accepted" and next_state.current == .02
