"""Synthetic callable decisions; no SAC policy qualification or training."""

import json
from dataclasses import replace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.training import hpo
from dsnnml.training.control_decision import evaluate_control_decision
from tests.training.test_control_checkpoint import identity
from tests.training.test_control_observation import build
from tests.training.test_parameter_control import control


def run(policy, state=None, observation=None, **options):
    return evaluate_control_decision(state or control(), observation or build(), policy,
        identity(), run_status="running", **options)


def test_success_is_a_proposal_with_owned_record_not_optimizer_write():
    state = control()
    updated, record = run(lambda observation: observation.learning_rate * 2, state)
    assert updated.current == .02 and state.current == .01
    assert record["outcome"] == "accepted" and record["applied"] is False
    json.dumps(record, allow_nan=False)
    record["after"]["current"] = 9
    assert updated.current == .02


@pytest.mark.parametrize("fallback", ["stop", "hold_last"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "bad", 2., 10 ** 1000])
def test_bad_actions_have_json_safe_fallback_evidence(fallback, bad):
    updated, record = run(lambda _: bad, control(fallback=fallback))
    assert updated.current == .01 and record["outcome"] == fallback
    assert record["reason"] == "invalid_action"
    json.dumps(record, allow_nan=False)


def test_policy_error_is_bounded_and_does_not_record_exception_message():
    def policy(_):
        raise RuntimeError("private details")
    _, record = run(policy)
    assert record["policy_error_type"] == "RuntimeError" and record["reason"] == "policy_error"
    assert "private details" not in json.dumps(record)


@pytest.mark.parametrize("field,value", [("remaining_epochs", 4), ("learning_rate", .03), ("contract", "demo")])
def test_inconsistent_observations_never_invoke_policy(field, value):
    with pytest.raises(ValueError):
        run(lambda _: pytest.fail("policy called"), observation=replace(build(), **{field: value}))


def test_cancellation_after_policy_cannot_become_fallback():
    token = CancellationToken()
    def policy(_):
        token.request("stop")
        return .02
    with pytest.raises(CancellationRequested):
        run(policy, cancellation_token=token)


def test_expired_policy_cannot_return_accepted_action(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(hpo.time, "monotonic", lambda: clock[0])
    def policy(_):
        clock[0] = 16.
        return .02
    with pytest.raises(TimeoutError):
        run(policy)
