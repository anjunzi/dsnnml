"""Request-bound settlement proof reuse; no training or runtime authorization."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_supervision


def setup(monkeypatch):
    monkeypatch.setattr(tpe_supervision, "_binding", lambda request, order:
                        (Path("jobs/child").absolute(), {"request": request.value}))
    monkeypatch.setattr(audit, "_snapshot", lambda *args: "same")
    return object(), SimpleNamespace(value=1, runtime=SimpleNamespace(run_id="child")), {"value": 1}


def test_settlement_key_binds_request_full_order_mode_and_operation(monkeypatch):
    repository, request, order = setup(monkeypatch)
    calls = []

    @audit.reuse_delivery_settlement
    def inspect(*args, **kwargs):
        calls.append(1)
        return {"proof": [len(calls)], "settlement_performed": False}

    @audit.audit_scope
    def operation():
        inspect(repository, request, order)["proof"].append(99)
        assert inspect(repository, request, order, mode="complete")["proof"] == [1]
        assert inspect(repository, request, order, mode="interrupted")["proof"] == [2]
        request.value = 2
        assert inspect(repository, request, order)["proof"] == [3]
        order["value"] = 2
        assert inspect(repository, request, order)["proof"] == [4]
    operation()
    assert not inspect(repository, request, order)["settlement_performed"]
    assert len(calls) == 5
    assert audit._CURRENT.get() is None


@pytest.mark.parametrize("fault", ["request", "order", "proof", "before_hit", "during_hit", "unavailable"])
def test_settlement_changes_and_optional_guard_failure(monkeypatch, fault):
    repository, request, order = setup(monkeypatch)
    probes, calls = [], []

    def snapshot(*args):
        probes.append(1)
        if fault == "unavailable" and len(probes) == 4:
            raise audit._CacheUnavailable("optional scan")
        change_at = {"proof": 2, "before_hit": 3, "during_hit": 4}.get(fault, 999)
        return len(probes) >= change_at
    monkeypatch.setattr(audit, "_snapshot", snapshot)

    @audit.reuse_delivery_settlement
    def inspect(*args, **kwargs):
        calls.append(1)
        if fault == "request":
            request.value += 1
        elif fault == "order":
            order["value"] += 1
        return len(calls)

    @audit.audit_scope
    def operation():
        assert inspect(repository, request, order) == 1
        return inspect(repository, request, order)
    if fault == "unavailable":
        assert operation() == 2  # Revalidate instead of returning a cached proof.
    else:
        with pytest.raises(ValueError, match="changed"):
            operation()
    assert audit._CURRENT.get() is None
