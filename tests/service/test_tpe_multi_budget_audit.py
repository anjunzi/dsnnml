"""Actual budget entry: costly numerics and complete snapshot are mocked."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_delivery_preparation_supervision as supervision
from dsnnml.service import tpe_supervision


@pytest.mark.parametrize("change_at", [None, 2, 3, 4])
def test_complete_multi_budget_reused_only_under_identical_snapshot(monkeypatch, change_at):
    calls, snapshots = [], []
    repo = object()
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="child"))
    monkeypatch.setattr(tpe_supervision, "_binding",
                        lambda *a, **k: (Path(".").absolute() / "child", {"multi": k.get("multi")}))

    def snapshot(*args, **kwargs):
        snapshots.append(kwargs)
        return change_at is not None and len(snapshots) >= change_at

    def proof(*args, **kwargs):
        calls.append(kwargs)
        return {"budget": [1]}

    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(supervision, "load_delivery_preparation_budget", proof)

    @audit.audit_scope
    def operation():
        result = supervision.load_multi_delivery_preparation_budget(repo, request, {}, {"prepared": 1})
        result["budget"].append("caller edit")
        assert supervision.load_multi_delivery_preparation_budget(repo, request, {}, {"prepared": 1}) == {"budget": [1]}

    if change_at is not None:
        with pytest.raises(ValueError, match="evidence changed"):
            operation()
        assert audit._CURRENT.get() is None
        return
    operation()
    assert len(calls) == 1, "same budget was fully recomputed"
    assert calls[0]["_multi"] is True
    assert all(value["_multi"] is True for value in snapshots)
    operation()
    assert len(calls) == 2
    assert audit._CURRENT.get() is None


def test_budget_payload_mutation_during_read_is_rejected(monkeypatch):
    repo = object()
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="child"))
    prepared = {"phase": "prepared"}
    monkeypatch.setattr(tpe_supervision, "_binding", lambda *a, **k: (Path(".").absolute() / "child", {}))
    monkeypatch.setattr(audit, "_snapshot", lambda *a, **k: {})

    def proof(*args, **kwargs):
        prepared["phase"] = "changed"
        return {}

    monkeypatch.setattr(supervision, "load_delivery_preparation_budget", proof)
    with pytest.raises(ValueError, match="budget arguments changed"):
        supervision.load_multi_delivery_preparation_budget(repo, request, {}, prepared)
    assert audit._CURRENT.get() is None


@pytest.mark.parametrize("changed", ["order", "prepared", "request"])
def test_budget_reuse_never_crosses_argument_identity(monkeypatch, changed):
    calls = []
    repository = object()
    request = SimpleNamespace(runtime=SimpleNamespace(run_id="child"))
    monkeypatch.setattr(tpe_supervision, "_binding",
                        lambda req, *a, **k: (Path(".").absolute() / req.runtime.run_id,
                                              {"run_id": req.runtime.run_id}))
    monkeypatch.setattr(audit, "_snapshot", lambda *a, **k: {})

    def proof(*args, **kwargs):
        calls.append(args)
        return {"observation": len(calls)}

    monkeypatch.setattr(supervision, "load_delivery_preparation_budget", proof)

    @audit.audit_scope
    def operation():
        first = supervision.load_multi_delivery_preparation_budget(repository, request, {}, {})
        next_request = SimpleNamespace(runtime=SimpleNamespace(run_id="other")) if changed == "request" else request
        second = supervision.load_multi_delivery_preparation_budget(
            repository, next_request, {"changed": True} if changed == "order" else {},
            {"changed": True} if changed == "prepared" else {})
        assert first == {"observation": 1}
        assert second == {"observation": 2}

    operation()
    assert len(calls) == 2
    assert audit._CURRENT.get() is None
