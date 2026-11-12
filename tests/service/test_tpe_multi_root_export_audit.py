"""Root export entry reuse; numerical proof and complete snapshot are mocked."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_export_supervision as supervision
from dsnnml.service import tpe_supervision


@pytest.mark.parametrize("change_at", [None, 2, 3, 4])
def test_multi_root_export_proof_reused_only_with_full_guard(monkeypatch, change_at):
    calls, snapshots = [], []
    repository = object()
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="root"))
    monkeypatch.setattr(tpe_supervision, "_binding",
                        lambda *a, **k: (Path(".").absolute() / "root", {"multi": k.get("multi")}))

    def snapshot(*args, **kwargs):
        snapshots.append(kwargs)
        return change_at is not None and len(snapshots) >= change_at

    def proof(*args, **kwargs):
        calls.append(kwargs)
        return {"proof": [1]}

    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(supervision, "_inspect_export_settlement", proof)

    @audit.audit_scope
    def operation():
        first = supervision.inspect_multi_export_settlement(repository, request, {})
        first["proof"].append("caller edit")
        assert supervision.inspect_multi_export_settlement(repository, request, {}) == {"proof": [1]}

    if change_at is not None:
        with pytest.raises(ValueError, match="evidence changed"):
            operation()
        assert audit._CURRENT.get() is None
        return
    operation()
    assert len(calls) == 1, "root export proof recomputed in one read-only operation"
    assert calls[0]["multi"] is True and calls[0]["_uncommitted"] is False
    assert snapshots and all(item["_multi"] is True for item in snapshots)
    operation()
    assert len(calls) == 2
    assert audit._CURRENT.get() is None
