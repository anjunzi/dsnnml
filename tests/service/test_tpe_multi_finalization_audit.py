"""Finalization read reuse; complete proof/snapshot are explicit test doubles."""

import pytest

from dsnnml.service import tpe_completion as completion
from dsnnml.service import tpe_delivery_audit as audit


@pytest.mark.parametrize("change_at", [None, 2, 3, 4])
def test_finalization_proof_reused_only_under_full_operation_guard(monkeypatch, change_at):
    calls, observations = [], []
    repository = object()

    def snapshot(*args, **kwargs):
        observations.append(kwargs)
        return change_at is not None and len(observations) >= change_at

    def proof(*args, **kwargs):
        calls.append(kwargs)
        return {"proof": [1], "recovery_authorized": False}

    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(completion, "_inspect_finalization_failure", proof)

    @audit.audit_scope
    def operation():
        result = completion.inspect_closed_multi_finalization_failure(repository, ".", "run")
        result["proof"].append("caller mutation")
        assert completion.inspect_closed_multi_finalization_failure(repository, ".", "run") == {
            "proof": [1], "recovery_authorized": False}

    if change_at is not None:
        with pytest.raises(ValueError, match="evidence changed"):
            operation()
    else:
        operation()
        assert len(calls) == 1
        operation()
        assert len(calls) == 2
        assert all(call["closed"] and call["_multi"] for call in calls)
        assert observations and all(value["_multi"] for value in observations)
    assert audit._CURRENT.get() is None
