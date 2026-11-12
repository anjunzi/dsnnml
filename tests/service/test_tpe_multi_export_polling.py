"""Real export claim; proof and owner bindings are synthetic, no model export."""

import time
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_preparation_supervision as preparation
from dsnnml.service import tpe_delivery_recovery_execution as execution
from dsnnml.service import tpe_delivery_recovery_supervision as supervision
from dsnnml.service.order_repository import AuthorityChangedError
from tests.service.test_tpe_multi_recovery_reservation import _prepared


def _export_fixture(tmp_path, monkeypatch):
    repo, child = _prepared(tmp_path, monkeypatch)
    ready = {"phase": "prepared", "source_run_id": "run", "child_run_id": child,
             "remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2,
             "target_trial": "tpe-delivery-recovery/trial-001"}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(child), execution.FIELD: ready})
    monkeypatch.setattr(preparation, "_preparation_budget_snapshot", lambda *a: dict(ready))
    monkeypatch.setattr(supervision, "load_multi_recovery_export_prepared", lambda *a: ready)
    context = SimpleNamespace(stage_id="stage", node_id="node", envelope=None, runtime=None)
    monkeypatch.setattr(execution, "prepare_multi_tpe_order", lambda *a: {"context": context})
    return repo, child, ready


@pytest.mark.parametrize("fault", [None, "cancel", "timeout", "ancestor"])
@pytest.mark.parametrize("poll", ["tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"])
def test_export_scan_retains_deadline_and_semantic_ancestry_fence(tmp_path, monkeypatch, fault, poll):
    repo, child, ready = _export_fixture(tmp_path, monkeypatch)
    token, calls, clock = CancellationToken(), [], [0.]
    if fault == "timeout":
        monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    original = execution.check_delivery_authorities

    def check(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    class ProbeFinished(Exception):
        pass

    def budget(*args, cancellation_token, **kwargs):
        for index in range(100):
            if index == 50 and fault == "cancel":
                token.request("cancel scan")
            if index == 50 and fault == "timeout":
                clock[0] = 101.
            cancellation_token.raise_if_requested(poll)
        if fault == "ancestor":
            with repo._connect() as connection:
                repo._upsert_run(connection, {**repo.get_run("run"), "error": "changed"})
        cancellation_token.raise_if_requested("tpe_before_recovery_execution_receipt")
        raise ProbeFinished

    monkeypatch.setattr(execution, "check_delivery_authorities", check)
    monkeypatch.setattr(preparation, "load_multi_delivery_preparation_budget", budget)
    expected = {"cancel": CancellationRequested, "timeout": TimeoutError,
                "ancestor": AuthorityChangedError}.get(fault, ProbeFinished)
    with pytest.raises(expected):
        execution.execute_multi_delivery_recovery(repo, tmp_path, "run", child, cancellation_token=token)
    assert len(calls) == (0 if fault in {"cancel", "timeout"} else 1)
    assert repo.get_run(child)[execution.FIELD]["phase"] == "executing"
    assert not (tmp_path / child / "tpe-delivery-recovery/execution-terminal.json").exists()


def test_export_preflight_shares_only_its_read_only_proofs(tmp_path, monkeypatch):
    from dsnnml.service import tpe_delivery_audit as audit

    repo, child, ready = _export_fixture(tmp_path, monkeypatch)
    calls = []

    @audit.reuse_multi_delivery_read
    def proof(*args, **kwargs):
        calls.append(True)
        return dict(ready)

    monkeypatch.setattr(audit, "_snapshot", lambda *a, **k: {"all_bytes": "unchanged"})
    monkeypatch.setattr(preparation, "load_multi_delivery_preparation_budget",
                        lambda *a, **k: proof(repo, tmp_path, "run", child))
    monkeypatch.setattr(execution, "load_multi_delivery_execution_prepared", proof)

    class BeforeWrite(Exception):
        pass

    def publish(*args):
        assert audit._CURRENT.get() is None, "read-only scope leaked into artifact writing"
        raise BeforeWrite

    monkeypatch.setattr(execution, "_publish", publish)
    with pytest.raises(BeforeWrite):
        execution.execute_multi_delivery_recovery(repo, tmp_path, "run", child)
    assert calls == [True], "same preflight rebuilt unchanged proof"
    assert audit._CURRENT.get() is None
