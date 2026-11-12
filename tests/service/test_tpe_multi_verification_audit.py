"""Real budget-reader boundary with mocked numerical proof and byte snapshots."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_delivery_preparation_supervision as supervision
from dsnnml.service import tpe_delivery_recovery as recovery


@pytest.mark.parametrize("change_at", [None, 2, 3, 4])
def test_verification_budget_reuses_source_only_inside_unchanged_read(monkeypatch, change_at):
    report = {"charged_seconds": 2., "remaining_seconds": 98., "reserved_epochs": 2}
    budget = {**report, "settlement_performed": True}
    record = {"run": {"status": "running", supervision.SUCCESS: {"verification": {}}}}
    repo = SimpleNamespace(get_run_with_order=lambda key: record)
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="child"))
    monkeypatch.setattr(supervision, "_binding", lambda *a, **k: (Path(".").absolute(), {}))
    monkeypatch.setattr(supervision, "_verification_budget_snapshot", lambda *a: budget)
    monkeypatch.setattr(supervision, "_read", lambda *a: b"{}")
    calls, scans = [], []

    def snapshot(*args, **kwargs):
        scans.append(True)
        return change_at is not None and len(scans) >= change_at

    def numerical(*args, **kwargs):
        calls.append(True)
        return {"checked": True}

    def settlement(*args, **kwargs):
        assert recovery.inspect_multi_delivery_recovery(repo, ".", "source", "child") == {"checked": True}
        assert recovery.inspect_multi_delivery_recovery(repo, ".", "source", "child") == {"checked": True}
        return report

    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(recovery, "_inspect_delivery_recovery", numerical)
    monkeypatch.setattr(supervision, "_inspect_delivery_preparation_settlement", settlement)
    if change_at is not None:
        with pytest.raises(ValueError, match="evidence changed"):
            supervision.load_multi_delivery_verification_budget(repo, request, {}, {})
        assert audit._CURRENT.get() is None
        return
    assert supervision.load_multi_delivery_verification_budget(repo, request, {}, {}) == budget
    assert len(calls) == 1, "one read rebuilt unchanged numerical source proof"
    assert supervision.load_multi_delivery_verification_budget(repo, request, {}, {}) == budget
    assert len(calls) == 2, "source proof escaped the read operation"
    assert audit._CURRENT.get() is None
