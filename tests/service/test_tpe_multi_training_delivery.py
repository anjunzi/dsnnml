"""Multi training-child publication bindings; numerical proofs tested separately."""

import copy

import pytest

from dsnnml.service import tpe_publication as publication
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT


@pytest.mark.parametrize("fault", [None, "phase", "settlement_performed", "recovery_authorized", "child_run_id", "source_run_id"])
def test_training_child_publication_requires_bound_completed_training_bill(monkeypatch, fault):
    parent = {"run": {"job_id": "parent"}}
    bill = dict(phase="trials_completed", settlement_performed=True, recovery_authorized=False,
                child_run_id="child", source_run_id="parent")
    child = {"run": {"job_id": "child", "source_job_id": "parent", "tpe_supervised_settlement": bill}}
    if fault:
        bill[fault] = "bad"
    records = (parent, child)
    calls = []
    def capture(repo, before, **kwargs):
        calls.append(kwargs)
        return copy.deepcopy(records)
    monkeypatch.setattr(publication, "capture_delivery_authorities", capture)
    if fault:
        with pytest.raises(ValueError, match="bound completed training"):
            publication._publication_authorities(None, child, _multi=True)
    else:
        assert publication._publication_authorities(None, child, _multi=True) == records
    assert calls == [{"_contract": MULTI_CONTRACT}]
