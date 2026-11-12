"""Explicit multi recovery publication routing; these guards do not prove numerics."""

import copy

import pytest

from dsnnml.service import tpe_delivery_recovery_supervision, tpe_publication
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT


def _records():
    source = {"run": {"job_id": "parent", "internal_execution_contract": MULTI_CONTRACT}}
    child = {"run": {"job_id": "child", "source_job_id": "parent",
                     "internal_execution_contract": MULTI_CONTRACT,
                     "tpe_recovery_export_settlement": {"source_run_id": "parent"}}}
    return source, child


def test_multi_publication_pins_recovery_ancestor_chain(monkeypatch):
    source, child = _records()
    calls = []

    def capture(repository, record, **kwargs):
        calls.append((record, kwargs))
        return (source, child)
    monkeypatch.setattr(tpe_publication, "capture_delivery_authorities", capture)
    assert tpe_publication._publication_authorities(None, child, _multi=True) == (source, child)
    assert calls == [(child, {"_contract": MULTI_CONTRACT})]


@pytest.mark.parametrize("fault", ["source", "self", "missing_bill", "missing_ancestor"])
def test_multi_publication_rejects_unbound_recovery(monkeypatch, fault):
    source, child = _records()
    if fault == "source":
        child["run"]["tpe_recovery_export_settlement"]["source_run_id"] = "elsewhere"
    elif fault == "self":
        child["run"]["tpe_recovery_export_settlement"]["source_run_id"] = "child"
    elif fault == "missing_bill":
        del child["run"]["tpe_recovery_export_settlement"]
    chain = (child,) if fault == "missing_ancestor" else (source, child)
    monkeypatch.setattr(tpe_publication, "capture_delivery_authorities", lambda *a, **k: chain)
    with pytest.raises(ValueError):
        tpe_publication._publication_authorities(None, child, _multi=True)


def test_multi_publication_reproves_recovery_bill_without_scalar_fallback(monkeypatch):
    evidence = {"version": "tpe-recovery-export-settlement-v1", "phase": "exported",
                "settlement_performed": False, "charged_seconds": 12}
    calls = []

    def inspect(*args, **kwargs):
        calls.append((args, kwargs))
        return copy.deepcopy(evidence)

    def forbidden(*args, **kwargs):
        raise AssertionError("wrong contract or root reader")
    monkeypatch.setattr(tpe_delivery_recovery_supervision, "inspect_multi_recovery_export_settlement", inspect)
    monkeypatch.setattr(tpe_delivery_recovery_supervision, "inspect_recovery_export_settlement", forbidden)
    monkeypatch.setattr(tpe_publication, "inspect_multi_export_settlement", forbidden)
    bill = {**evidence, "settlement_performed": True}
    tpe_publication._verify_source_bill("repo", "request", "order", bill, _multi=True)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="source bill changed"):
        tpe_publication._verify_source_bill("repo", "request", "order",
                                          {**bill, "charged_seconds": 11}, _multi=True)


@pytest.mark.parametrize("field", ["tpe_publication", "tpe_publication_settlement"])
@pytest.mark.parametrize("fault", [None, "missing", "phase", "source", "child", "scalar", "other_execution"])
def test_source_proof_continues_revalidation_after_recovery_publication_claim(tmp_path, monkeypatch, field, fault):
    from dsnnml.service import tpe_delivery_recovery as recovery

    source, child = _records()
    child["run"][field] = {"phase": "publishing"}
    child["run"][recovery.FIELD] = {"phase": "exported", "source_run_id": "parent", "child_run_id": "child"}
    if fault == "missing":
        del child["run"][recovery.FIELD]
    elif fault in {"phase", "source", "child"}:
        key = {"phase": "phase", "source": "source_run_id", "child": "child_run_id"}[fault]
        child["run"][recovery.FIELD][key] = "elsewhere"
    elif fault == "other_execution":
        child["run"]["tpe_recovery_reservation"] = {}
    monkeypatch.setattr(recovery, "_inspect_retry_lineage", lambda *a, **k: (source, child))

    class ReachedAuthorityRevalidation(Exception):
        pass

    def capture(*args, **kwargs):
        raise ReachedAuthorityRevalidation
    monkeypatch.setattr(recovery, "capture_delivery_authorities", capture)
    with pytest.raises(ReachedAuthorityRevalidation if fault is None else ValueError):
        recovery._inspect_delivery_recovery(None, tmp_path, "parent", "child",
            cancellation_token=None, _historical=False, multi=fault != "scalar")
