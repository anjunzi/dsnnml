"""Actual vector reader entry points; mocked costly proofs and snapshot guard."""

from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_delivery_recovery as recovery


def test_authority_coverage_requires_exact_owner_records_and_live_scope(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    repository = object()
    records = ({"run": {"job_id": "root", "status": "failed"}},
               {"run": {"job_id": "child", "status": "running"}})
    saved_context = []

    @audit.audit_scope
    def guarded():
        def operation():
            assert audit.authorities_are_guarded(repository, records)
            assert not audit.authorities_are_guarded(object(), records)
            assert not audit.authorities_are_guarded(repository, records[:-1])
            assert not audit.authorities_are_guarded(repository, records[::-1])
            assert not audit.authorities_are_guarded(repository, ({"run": {"job_id": "root"}}, records[1]))
            context = copy_context()
            saved_context.append(context)
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert not pool.submit(context.run, audit.authorities_are_guarded, repository, records).result()
            audit._CURRENT.get()[2]["reuse"] = False
            assert not audit.authorities_are_guarded(repository, records)
            audit._CURRENT.get()[2]["reuse"] = True

        audit._reuse_observation(repository, "exact-coverage", operation,
                                 lambda: (records, (), "identity"), coverage_root=tmp_path)
        assert not audit.authorities_are_guarded(repository, records)

    guarded()
    assert not saved_context[0].run(audit.authorities_are_guarded, repository, records)
    assert audit._CURRENT.get() is None


@pytest.mark.parametrize("prepared", [False, True])
def test_nested_vector_readers_reuse_only_within_one_audit(monkeypatch, prepared):
    calls = []
    snapshots = []
    def snapshot(*args, **kwargs):
        snapshots.append(kwargs)
        return {"all_bytes_and_authorities": "unchanged"}
    monkeypatch.setattr(audit, "_snapshot", snapshot)
    def proof(*args, **kwargs):
        calls.append(kwargs)
        return {"proof": [1]}
    monkeypatch.setattr(recovery, "_load_prepared_delivery" if prepared else "_inspect_delivery_recovery", proof)
    reader = recovery.load_prepared_multi_delivery_recovery if prepared else recovery.inspect_multi_delivery_recovery
    repository = SimpleNamespace(get_run_with_order=lambda key: {"run": {"status": "running"}})

    @audit.audit_scope
    def nested():
        return reader(repository, ".", "root", "child")

    @audit.audit_scope
    def operation():
        nested()["proof"].append("caller edit")
        assert nested() == {"proof": [1]}
    operation()
    assert len(calls) == 1, "unchanged nested vector proof was fully recomputed"
    assert calls[0]["multi"] is True
    assert snapshots and all(item.get("_multi") is True for item in snapshots)
    operation()
    assert len(calls) == 2, "proof escaped the request-local audit"
    assert audit._CURRENT.get() is None


@pytest.mark.parametrize("fault", ["file", "authority", "identity"])
def test_real_vector_snapshot_fences_changes(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_cnn_execution
    from tests.service.test_tpe_multi_retry_registration import _source, _status
    from tests.service.test_tpe_retry_registration import child

    repository, _, source = _source(tmp_path)
    proposal = child(source, "audit")
    repository.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repository, target, proposal, "running")
    payload = target / "checkpoint-probe.bin"
    payload.write_bytes(b"original")
    calls = []
    def proof(*args, **kwargs):
        calls.append(1)
        return {"synthetic_numerics": True}
    monkeypatch.setattr(recovery, "_inspect_delivery_recovery", proof)
    @audit.audit_scope
    def operation():
        recovery.inspect_multi_delivery_recovery(repository, tmp_path, "run", target.name)
        if fault == "file":
            payload.write_bytes(b"modified")
        elif fault == "authority":
            with repository._connect() as connection:
                repository._upsert_run(connection, {**source["run"], "error": "changed"})
        else:
            original = tpe_cnn_execution.tpe_search_identity
            def changed(*args, **kwargs):
                identity, data = original(*args, **kwargs)
                return identity + "-changed", data
            monkeypatch.setattr(tpe_cnn_execution, "tpe_search_identity", changed)
        with pytest.raises(ValueError, match="evidence changed"):
            recovery.inspect_multi_delivery_recovery(repository, tmp_path, "run", target.name)
    operation()
    assert len(calls) == 1


@pytest.mark.parametrize("change_at", [2, 3, 4])
@pytest.mark.parametrize("prepared", [False, True])
def test_vector_byte_or_authority_change_never_reuses(monkeypatch, prepared, change_at):
    probes = []
    def snapshot(*args, **kwargs):
        probes.append(1)
        return len(probes) >= change_at
    monkeypatch.setattr(audit, "_snapshot", snapshot)
    monkeypatch.setattr(recovery, "_load_prepared_delivery" if prepared else "_inspect_delivery_recovery",
                        lambda *a, **k: {"proof": True})
    reader = recovery.load_prepared_multi_delivery_recovery if prepared else recovery.inspect_multi_delivery_recovery
    @audit.audit_scope
    def operation():
        repository = SimpleNamespace(get_run_with_order=lambda key: {"run": {"status": "running"}})
        reader(repository, ".", "root", "child")
        reader(repository, ".", "root", "child")
    with pytest.raises(ValueError, match="evidence changed"):
        operation()
    assert audit._CURRENT.get() is None
