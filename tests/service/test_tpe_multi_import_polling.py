"""Actual import claim/transaction; numerical budget proof deliberately mocked."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_preparation_supervision as supervision
from dsnnml.service import tpe_delivery_recovery as recovery
from dsnnml.service.order_repository import AuthorityChangedError
from tests.service.test_tpe_multi_recovery_reservation import _prepared


@pytest.mark.parametrize("fault", [None, "cancel", "timeout", "ancestor"])
@pytest.mark.parametrize("poll", ["tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"])
def test_import_scan_polls_cancel_without_requerying_ancestry_per_chunk(tmp_path, monkeypatch, fault, poll):
    repository, child = _prepared(tmp_path, monkeypatch)
    recovery.reserve_multi_delivery_recovery(repository, tmp_path, "run", child)
    monkeypatch.setattr(supervision, "_require_verification_seal", lambda *a: None)
    calls = []
    original = recovery.check_delivery_authorities
    token = CancellationToken()
    clock = [0.]
    if fault == "timeout":
        monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])

    def check(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    class ProbeFinished(Exception):
        pass

    def budget(repo, root, record, ready, guard, **kwargs):
        for index in range(100):
            if fault == "cancel" and index == 50:
                token.request("cancel during chunk scan")
            if fault == "timeout" and index == 50:
                clock[0] = 101.
            guard.raise_if_requested(poll)
        if fault == "ancestor":
            changed = {**repo.get_run("run"), "error": "changed during scan"}
            with repo._connect() as connection:
                repo._upsert_run(connection, changed)
        guard.raise_if_requested("tpe_before_delivery_import_directory")
        raise ProbeFinished

    monkeypatch.setattr(recovery, "check_delivery_authorities", check)
    monkeypatch.setattr(recovery, "_effective_import_budget", budget)
    expected = {"cancel": CancellationRequested, "timeout": TimeoutError,
                "ancestor": AuthorityChangedError}.get(fault, ProbeFinished)
    with pytest.raises(expected):
        recovery.prepare_multi_delivery_recovery(repository, tmp_path, "run", child, cancellation_token=token)
    assert len(calls) == (0 if fault in {"cancel", "timeout"} else 1)
    actual = repository.get_run(child)[recovery.FIELD]
    assert actual["phase"] == ("preparing" if fault == "ancestor" else "preparation_failed")
    assert not (tmp_path / child / "tpe-delivery-recovery").exists()


def test_import_preflight_shares_reads_but_exits_before_writes(tmp_path, monkeypatch):
    from dsnnml.service import tpe_delivery_audit as audit

    repo, child = _prepared(tmp_path, monkeypatch)
    ready = recovery.reserve_multi_delivery_recovery(repo, tmp_path, "run", child)
    monkeypatch.setattr(supervision, "_require_verification_seal", lambda *a: None)
    calls = []

    @audit.reuse_multi_delivery_read
    def proof(*args, **kwargs):
        calls.append(True)
        return ready["evidence"]

    def budget(*args, **kwargs):
        proof(repo, tmp_path, "run", child)
        return ready

    class BeforeWrite(Exception):
        pass

    def publish(*args):
        assert audit._CURRENT.get() is None, "read-only scope leaked into import writes"
        raise BeforeWrite

    monkeypatch.setattr(audit, "_snapshot", lambda *a, **k: {"all_bytes": "unchanged"})
    monkeypatch.setattr(recovery, "_effective_import_budget", budget)
    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", proof)
    monkeypatch.setattr(recovery, "_publish", publish)
    with pytest.raises(BeforeWrite):
        recovery.prepare_multi_delivery_recovery(repo, tmp_path, "run", child)
    assert calls == [True], "same import preflight rebuilt unchanged proof"
    assert audit._CURRENT.get() is None
