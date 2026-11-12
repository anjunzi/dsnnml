"""Nested multi settlement reuse counters; actual entry, mocked expensive proof."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_delivery_recovery_supervision as supervision
from dsnnml.service import tpe_supervision


@pytest.mark.parametrize("mode", ["complete", "interrupted", "uncommitted"])
@pytest.mark.parametrize("change_at", [None, 2, 3, 4])
def test_nested_multi_settlement_proof_is_request_local_and_detached(monkeypatch, mode, change_at):
    calls, snapshots = [], []
    repo = object()
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="child"))
    monkeypatch.setattr(tpe_supervision, "_binding",
                        lambda *a, **k: (Path(".").absolute() / "child", {"multi": k.get("multi")}))

    def snapshot(*args, **kwargs):
        snapshots.append(kwargs)
        return {"all_ancestor_bytes": change_at is not None and len(snapshots) >= change_at}

    def proof(*args, **kwargs):
        calls.append(kwargs)
        return {"proof": [1]}
    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(supervision, "_inspect_recovery_export_settlement", proof)

    @audit.audit_scope
    def operation():
        result = supervision.inspect_multi_recovery_export_settlement(repo, request, {}, mode=mode)
        result["proof"].append("mutated caller copy")
        assert supervision.inspect_multi_recovery_export_settlement(repo, request, {}, mode=mode) == {"proof": [1]}
    if change_at is not None:
        with pytest.raises(ValueError, match="evidence changed"):
            operation()
        assert len(calls) == 1 and audit._CURRENT.get() is None
        return
    operation()
    assert len(calls) == 1
    assert calls[0]["multi"] is True and calls[0]["mode"] == mode
    assert snapshots and all(item.get("_multi") is True for item in snapshots)
    operation()
    assert len(calls) == 2
    assert audit._CURRENT.get() is None
