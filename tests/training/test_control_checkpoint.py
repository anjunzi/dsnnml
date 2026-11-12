"""Pure control snapshot checks, not actual training resume evidence."""

import json

import pytest

from dsnnml.training.control_checkpoint import (
    encode_control_checkpoint,
    restore_control_checkpoint,
    restore_control_training_state,
)
from tests.training.test_parameter_control import control, decide


def identity():
    return dict(run_id="source", node_id="cnn", candidate_id="trial-1",
                policy_id="fixed-policy", policy_version="1", policy_sha256="a" * 64)


def snapshot():
    initial = control()
    state, _ = decide(initial)
    return initial, state, encode_control_checkpoint(state, initial, identity(), completed_epoch=3)


def test_roundtrip_preserves_decision_and_rejects_same_epoch_replay():
    initial, state, raw = snapshot()
    restored = restore_control_checkpoint(raw, initial, identity(), completed_epoch=3)
    assert restored == state
    with pytest.raises(ValueError):
        decide(restored)
    assert decide(restored, completed_epoch=5)[0].last_epoch == 5


@pytest.mark.parametrize("field", list(identity()))
def test_other_source_or_policy_rejected(field):
    initial, _, raw = snapshot()
    expected = identity()
    expected[field] = "b" * 64 if field == "policy_sha256" else "other"
    with pytest.raises(ValueError):
        restore_control_checkpoint(raw, initial, expected, completed_epoch=3)


@pytest.mark.parametrize("section,key,value", [
    ("initial", "current", .03), ("state", "interval", 1),
    ("state", "last_epoch", True), ("state", "last_epoch", 5),
    ("state", "current", float("nan")), ("state", "unexpected", 1),
])
def test_modified_plan_or_state_rejected(section, key, value):
    initial, _, raw = snapshot()
    payload = json.loads(raw)
    payload[section][key] = value
    with pytest.raises(ValueError):
        restore_control_checkpoint(json.dumps(payload).encode(), initial, identity(), completed_epoch=3)


def test_limits_duplicates_and_authoritative_epoch():
    initial, _, raw = snapshot()
    for bad in (b" " * 8193, b'{"schema_version":"1.0","schema_version":"1.0"}', b"[]"):
        with pytest.raises(ValueError):
            restore_control_checkpoint(bad, initial, identity(), completed_epoch=3)
    with pytest.raises(ValueError):
        restore_control_checkpoint(raw, initial, identity(), completed_epoch=2)


def test_stop_and_initial_roundtrip():
    initial = control()
    for state, epoch in ((initial, 0), (decide(initial, proposed_lr=0)[0], 3)):
        raw = encode_control_checkpoint(state, initial, identity(), completed_epoch=epoch)
        assert restore_control_checkpoint(raw, initial, identity(), completed_epoch=epoch) == state


@pytest.mark.parametrize("epoch", [5, 7, 8])
def test_training_cannot_advance_past_missing_control_decision(epoch):
    initial, state, _ = snapshot()
    with pytest.raises(ValueError, match="decision is missing"):
        encode_control_checkpoint(state, initial, identity(), completed_epoch=epoch)


def test_final_epoch_uses_last_nonterminal_decision():
    initial, state, _ = snapshot()
    for epoch in (5, 7):
        state, _ = decide(state, completed_epoch=epoch)
    raw = encode_control_checkpoint(state, initial, identity(), completed_epoch=8)
    assert restore_control_checkpoint(raw, initial, identity(), completed_epoch=8) == state


def test_actual_adam_state_rate_binding_without_training():
    import torch

    initial, state, raw = snapshot()
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=state.current)
    checkpoint = dict(control_snapshot=raw.decode("utf-8"), completed_epoch=3, optimizer_state_dict=optimizer.state_dict())
    assert restore_control_training_state(checkpoint, initial, identity()) == state
    checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] = .03
    with pytest.raises(ValueError, match="learning rate differs"):
        restore_control_training_state(checkpoint, initial, identity())
    assert optimizer.param_groups[0]["lr"] == state.current


@pytest.mark.parametrize("groups", [None, [], [{}], [{"lr": True}], [{"lr": float("nan")}],
                                    [{"lr": .02}, {"lr": .01}], [{"lr": .02}] * 65])
def test_all_optimizer_groups_must_match(groups):
    initial, _, raw = snapshot()
    checkpoint = dict(control_snapshot=raw.decode("utf-8"), completed_epoch=3, optimizer_state_dict={"param_groups": groups})
    with pytest.raises(ValueError):
        restore_control_training_state(checkpoint, initial, identity())


def test_stopped_control_cannot_resume_training():
    initial = control()
    state, _ = decide(initial, proposed_lr=0)
    raw = encode_control_checkpoint(state, initial, identity(), completed_epoch=3)
    with pytest.raises(ValueError, match="cannot resume"):
        restore_control_training_state(dict(control_snapshot=raw.decode("utf-8"), completed_epoch=3), initial, identity())
    with pytest.raises(ValueError, match="advanced after stop"):
        encode_control_checkpoint(state, initial, identity(), completed_epoch=4)
