"""Error routing uses independently verifying branches, never hint payloads."""

from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_seed_root_settlement_reconciliation as reconciliation
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.tpe_seed_root_completion import _close_failed_finalization
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD


@pytest.mark.parametrize("mode", ["normal", "settled", "settling", "preclaim", "missing_stop", "unclaimed", "reconciling", "proof_error"])
def test_failure_coordination_preserves_errors_and_does_not_redispatch(monkeypatch, mode):
    failure = RuntimeError("original finalization failure")
    execution_error = RuntimeError("settlement worker failed")
    if mode != "missing_stop":
        execution_error.seeded_root_settlement_stopped = {"untrusted": "routing hint only"}
    events = []
    phase = "settled" if mode == "proof_error" else mode
    repository = SimpleNamespace(get_run_with_order=lambda run_id: {
        "run": {} if mode == "preclaim" else {ROOT_FINALIZATION_SETTLEMENT_FIELD: {"phase": phase}}})

    def execute(*args):
        events.append("execute")
        if mode == "normal":
            return {"settlement": {"verified": "normal"}}
        raise execution_error

    def reload(*args):
        events.append("reload")
        if mode == "proof_error":
            raise ValueError("independent proof rejected")
        return {"settlement": {"verified": "settled"}}

    def reconcile(*args):
        events.append("reconcile")
        return {"reconciliation": {"verified": mode}}

    monkeypatch.setattr(supervision, "execute_owned_root_finalization_settlement", execute)
    monkeypatch.setattr(supervision, "load_owned_root_finalization_settlement", reload)
    monkeypatch.setattr(reconciliation, "reconcile_stopped_root_settlement", reconcile)
    if mode in {"normal", "settled", "settling", "preclaim"}:
        assert _close_failed_finalization(repository, "unused", "run", failure) == {"verified": mode}
    elif mode == "proof_error":
        with pytest.raises(ValueError, match="independent proof rejected"):
            _close_failed_finalization(repository, "unused", "run", failure)
    else:
        with pytest.raises(RuntimeError) as caught:
            _close_failed_finalization(repository, "unused", "run", failure)
        assert caught.value is execution_error
    assert events == ["execute"] + (["reload"] if mode in {"settled", "proof_error"}
                                    else ["reconcile"] if mode in {"settling", "preclaim"} else [])
    if mode != "normal":
        assert failure.seeded_root_settlement_execution_error == "settlement worker failed"
