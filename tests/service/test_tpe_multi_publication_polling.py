"""Real publication transaction; numerical export proof is explicitly mocked."""

import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_publication as publication
from dsnnml.service.order_repository import AuthorityChangedError
from tests.service.test_tpe_multi_recovery_reservation import _prepared


@pytest.mark.parametrize("fault", [None, "cancel", "timeout", "ancestor"])
@pytest.mark.parametrize("poll", ["tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"])
def test_publication_scan_retains_deadline_and_ancestry_fences(tmp_path, monkeypatch, fault, poll):
    repo, child = _prepared(tmp_path, monkeypatch)
    bill = {"version": "tpe-recovery-export-settlement-v1", "phase": "exported",
            "source_run_id": "run", "child_run_id": child, "settlement_performed": True,
            "remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(child), "tpe_recovery_export_settlement": bill})
    original, calls = publication._check_authorities, []
    token, clock = CancellationToken(), [0.]
    if fault == "timeout":
        monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    def check(*args):
        calls.append(True)
        return original(*args)

    class ProbeFinished(Exception):
        pass

    def verify(*args, cancellation_token, **kwargs):
        for index in range(100):
            if index == 50 and fault == "cancel":
                token.request("cancel publication scan")
            if index == 50 and fault == "timeout":
                clock[0] = 101.
            cancellation_token.raise_if_requested(poll)
        if fault == "ancestor":
            with repo._connect() as connection:
                repo._upsert_run(connection, {**repo.get_run("run"), "error": "changed during scan"})
        cancellation_token.raise_if_requested("tpe_publication_copy")
        raise ProbeFinished

    monkeypatch.setattr(publication, "_check_authorities", check)
    monkeypatch.setattr(publication, "_verify_source_bill", verify)
    expected = {"cancel": CancellationRequested, "timeout": TimeoutError,
                "ancestor": AuthorityChangedError}.get(fault, ProbeFinished)
    with pytest.raises(expected):
        publication.publish_multi_tpe_delivery(repo, tmp_path, child, cancellation_token=token)
    assert len(calls) == (1 if fault in {"cancel", "timeout"} else 2)
    assert repo.get_run(child)[publication.FIELD]["phase"] == (
        "publishing" if fault == "ancestor" else "canceled" if fault == "cancel" else "failed")
    assert not (tmp_path / child / "tpe-publication.json").exists()


@pytest.mark.parametrize("fault", [None, "cancel", "ancestor", "fallback"])
def test_publication_semantic_poll_inside_full_read_guard(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_delivery_audit as audit
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT

    repo, child = _prepared(tmp_path, monkeypatch)
    bill = {"version": "tpe-recovery-export-settlement-v1", "phase": "exported",
            "source_run_id": "run", "child_run_id": child, "settlement_performed": True,
            "remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(child), "tpe_recovery_export_settlement": bill})
    original, calls = publication._check_authorities, []
    token = CancellationToken()

    def check(*args):
        calls.append(True)
        return original(*args)

    class ProbeFinished(Exception):
        pass

    @audit.audit_scope
    def verify(*args, cancellation_token, **kwargs):
        def snapshot():
            return (capture_delivery_authorities(repo, repo.get_run_with_order(child), _contract=MULTI_CONTRACT), (), "identity")

        def operation():
            for index in range(100):
                if index == 50 and fault == "cancel":
                    token.request("stop guarded proof")
                cancellation_token.raise_if_requested("cnn_read")
            if fault == "ancestor":
                with repo._connect() as connection:
                    repo._upsert_run(connection, {**repo.get_run("run"), "error": "changed"})

        if fault == "fallback":
            audit._CURRENT.get()[2]["reuse"] = False
        audit._reuse_observation(repo, "probe", operation, snapshot, coverage_root=tmp_path)
        cancellation_token.raise_if_requested("tpe_publication_copy")
        raise ProbeFinished

    monkeypatch.setattr(publication, "_check_authorities", check)
    monkeypatch.setattr(publication, "_verify_source_bill", verify)
    expected = {"cancel": CancellationRequested, "ancestor": ValueError}.get(fault, ProbeFinished)
    with pytest.raises(expected):
        publication.publish_multi_tpe_delivery(repo, tmp_path, child, cancellation_token=token)
    assert len(calls) == (102 if fault == "fallback" else 2 if fault is None else 1)
    assert audit._CURRENT.get() is None
