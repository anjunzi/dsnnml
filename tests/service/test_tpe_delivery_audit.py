"""Byte guards and nested proof reuse; real service integration is separate."""

from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_delivery_audit as audit


@pytest.fixture(autouse=True, params=["source", "prepared", "settlement", "export", "interrupted"])
def proof_kind(request, monkeypatch):
    if request.param == "prepared":
        monkeypatch.setattr(audit, "reuse_delivery_evidence", audit.reuse_prepared_delivery)
    elif request.param in {"settlement", "export", "interrupted"}:
        from dsnnml.service import tpe_supervision

        monkeypatch.setattr(tpe_supervision, "_binding", lambda request, order:
            (Path(request.jobs_root).absolute() / request.runtime.run_id,
             {"source": request.source_id, "historical": request.historical}))

        def adapter(function):
            decorator = {"export": audit.reuse_committed_export,
                         "interrupted": audit.reuse_interrupted_export,
                         "settlement": audit.reuse_delivery_settlement}[request.param]

            @decorator
            def inspect(repository, request, order, *, mode="complete", cancellation_token=None, _uncommitted=False):
                return function(repository, request.jobs_root, request.source_id, request.runtime.run_id,
                                _historical=request.historical, cancellation_token=cancellation_token)

            def wrapped(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
                request = SimpleNamespace(jobs_root=jobs_root, source_id=source_id, historical=_historical,
                                          runtime=SimpleNamespace(run_id=child_id))
                return inspect(repository, request, {}, cancellation_token=cancellation_token)
            return wrapped
        monkeypatch.setattr(audit, "reuse_delivery_evidence", adapter)


def test_prepared_modes_are_distinct_and_default_modes_are_canonical(monkeypatch):
    monkeypatch.setattr(audit, "_snapshot", lambda *args: "same")
    calls = []

    @audit.reuse_prepared_delivery
    def inspect(*args, **kwargs):
        calls.append(kwargs)
        return {"proof": [len(calls)]}

    @audit.audit_scope
    def operation():
        repository = object()
        assert inspect(repository, ".", "root", "child") == {"proof": [1]}
        assert inspect(repository, ".", "root", "child", executing=False, terminal=False) == {"proof": [1]}
        for index, modes in enumerate(({"executing": True}, {"terminal": True},
                                       {"terminal": True, "_historical": True}), 2):
            assert inspect(repository, ".", "root", "child", **modes) == {"proof": [index]}
        assert inspect(repository, ".", "root", "child") == {"proof": [1]}
    operation()
    assert len(calls) == 4


def test_nested_proof_reuse_is_local_and_results_are_detached(monkeypatch):
    calls = []
    monkeypatch.setattr(audit, "_snapshot", lambda *args: {"bytes": "same"})

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return {"proof": [1]}

    repository = object()

    @audit.audit_scope
    def operation():
        inspect(repository, ".", "root", "child")["proof"].append(2)
        assert inspect(repository, ".", "root", "child") == {"proof": [1]}

    operation()
    assert len(calls) == 1
    operation()
    assert len(calls) == 2
    assert audit._CURRENT.get() is None


def test_uncommitted_export_never_uses_cached_committed_proof(monkeypatch):
    monkeypatch.setattr("dsnnml.service.tpe_supervision._binding", lambda *a: (Path.cwd() / "run", {}))
    monkeypatch.setattr(audit, "_snapshot", lambda *a: "same")
    calls = []

    @audit.reuse_committed_export
    def inspect(*args, **kwargs):
        calls.append(kwargs["_uncommitted"])
        return {"uncommitted": kwargs["_uncommitted"]}

    @audit.audit_scope
    def operation():
        repository = object()
        request = SimpleNamespace(runtime=SimpleNamespace(run_id="run"))
        assert inspect(repository, request, {}) == {"uncommitted": False}
        for _ in range(2):
            assert inspect(repository, request, {}, _uncommitted=True) == {"uncommitted": True}
        assert inspect(repository, request, {}) == {"uncommitted": False}

    operation()
    assert calls == [False, True, True]


@pytest.mark.parametrize("change_at", [2, 3, 4])
def test_changes_during_proof_before_hit_and_during_hit_are_rejected(monkeypatch, change_at):
    probes = []

    def snapshot(*args):
        probes.append(1)
        return len(probes) >= change_at

    monkeypatch.setattr(audit, "_snapshot", snapshot)

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        return {"proof": True}

    @audit.audit_scope
    def operation():
        repository = object()
        inspect(repository, ".", "root", "child")
        inspect(repository, ".", "root", "child")

    with pytest.raises(ValueError, match="evidence changed"):
        operation()
    assert audit._CURRENT.get() is None


def test_failure_never_creates_a_reusable_proof(monkeypatch):
    monkeypatch.setattr(audit, "_snapshot", lambda *args: "same")
    calls = []

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        raise ValueError("bad tensors")

    @audit.audit_scope
    def operation():
        repository = object()
        for _ in range(2):
            with pytest.raises(ValueError, match="bad tensors"):
                inspect(repository, ".", "root", "child")
    operation()
    assert len(calls) == 2


def test_tree_compares_bytes_and_names_not_mtime(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"one")
    first = audit._tree(tmp_path, None)
    path.write_bytes(b"two")
    assert audit._tree(tmp_path, None) != first
    path.write_bytes(b"one")
    assert audit._tree(tmp_path, None) == first
    directory = tmp_path / "empty"
    directory.mkdir()
    assert audit._tree(tmp_path, None) != first
    directory.rmdir()
    path.rename(tmp_path / "renamed")
    assert audit._tree(tmp_path, None) != first


def test_tree_bounds_and_cancellation(tmp_path, monkeypatch):
    (tmp_path / "file").write_bytes(b"123")
    monkeypatch.setattr(audit, "_MAX_BYTES", 2)
    with pytest.raises(ValueError, match="byte limit"):
        audit._tree(tmp_path, None)
    monkeypatch.setattr(audit, "_MAX_ENTRIES", 1)
    with pytest.raises(ValueError, match="entry limit"):
        audit._tree(tmp_path, None)

    class Canceled:
        def raise_if_requested(self, point):
            raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        audit._tree(tmp_path, Canceled())


@pytest.mark.parametrize("fault", ["bytes", "added", "deleted", "authority", "identity", "cancel"])
def test_reuse_guards_real_lineage_files_and_identity(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_cnn_execution, tpe_order_contract
    from tests.service.test_tpe_delivery_authority import lineage

    repository, ids = lineage(tmp_path)
    for run_id in ids:
        directory = tmp_path / run_id
        directory.mkdir()
        (directory / "evidence").write_bytes(b"original")
    identity = ["current data and implementation"]
    monkeypatch.setattr(tpe_order_contract, "prepare_tpe_order", lambda *args: {
        "context": SimpleNamespace(), "spec": {}, "timeout_seconds": 120, "max_reserved_epochs": 2})
    monkeypatch.setattr(tpe_cnn_execution, "tpe_search_identity", lambda *args: (identity[0], {}))
    calls = []

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return {"proof": True}

    class Token:
        canceled = False
        def raise_if_requested(self, point):
            if self.canceled:
                raise RuntimeError("canceled")
    token = Token()

    @audit.audit_scope
    def operation():
        inspect(repository, tmp_path, ids[-2], ids[-1], cancellation_token=token)
        ancestor = tmp_path / ids[0]
        if fault == "bytes":
            (ancestor / "evidence").write_bytes(b"modified")
        elif fault == "added":
            (ancestor / "new").write_bytes(b"new")
        elif fault == "deleted":
            (ancestor / "evidence").unlink()
        elif fault == "authority":
            repository.upsert_run({**repository.get_run(ids[0]), "diagnostic_change": True})
        elif fault == "identity":
            identity[0] = "other dataset or implementation"
        else:
            token.canceled = True
        with pytest.raises(RuntimeError if fault == "cancel" else ValueError,
                           match="canceled" if fault == "cancel" else "evidence changed"):
            inspect(repository, tmp_path, ids[-2], ids[-1], cancellation_token=token)

    operation()
    assert len(calls) == 1
    assert audit._CURRENT.get() is None


def test_historical_mode_and_repository_are_not_interchangeable(monkeypatch):
    monkeypatch.setattr(audit, "_snapshot", lambda *args: "same")
    calls = []

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return len(calls)

    @audit.audit_scope
    def operation():
        first, second = object(), object()
        assert inspect(first, ".", "root", "child") == 1
        assert inspect(first, ".", "root", "child", _historical=True) == 2
        assert inspect(second, ".", "root", "child") == 3
        assert inspect(first, ".", "root", "child") == 1
    operation()


def test_inherited_closed_scope_does_not_outlive_operation(monkeypatch):
    monkeypatch.setattr(audit, "_snapshot", lambda *args: "same")
    calls = []
    repository = object()

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return len(calls)

    @audit.audit_scope
    def operation():
        assert inspect(repository, ".", "root", "child") == 1
        return copy_context()

    inherited = operation()
    assert inherited.run(inspect, repository, ".", "root", "child") == 2
    assert inherited.run(inspect, repository, ".", "root", "child") == 3


@pytest.mark.parametrize("limit,value", [("_MAX_ENTRIES", 1), ("_MAX_BYTES", 2)])
def test_cache_scan_limits_do_not_reject_complete_validation(tmp_path, monkeypatch, limit, value):
    (tmp_path / "unrelated-log").write_bytes(b"data")
    monkeypatch.setattr(audit, limit, value)
    scans, calls = [], []

    def snapshot(*args):
        scans.append(1)
        return audit._tree(tmp_path, None)
    monkeypatch.setattr(audit, "_snapshot", snapshot)

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return {"full_validation": len(calls)}

    @audit.audit_scope
    def operation():
        repository = object()
        assert inspect(repository, tmp_path, "root", "child") == {"full_validation": 1}
        assert inspect(repository, tmp_path, "root", "child") == {"full_validation": 2}
    operation()
    assert len(scans) == 1  # No repeated unavailable scans within this operation.


def test_unavailable_scan_after_hit_revalidates_instead_of_returning_cache(tmp_path, monkeypatch):
    (tmp_path / "file").write_bytes(b"data")
    scans, calls = [], []

    def snapshot(*args):
        scans.append(1)
        if len(scans) == 4:  # After taking a cached result, before returning it.
            monkeypatch.setattr(audit, "_MAX_ENTRIES", 1)
        return audit._tree(tmp_path, None)
    monkeypatch.setattr(audit, "_snapshot", snapshot)

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return len(calls)

    @audit.audit_scope
    def operation():
        repository = object()
        assert inspect(repository, tmp_path, "root", "child") == 1
        assert inspect(repository, tmp_path, "root", "child") == 2
        assert inspect(repository, tmp_path, "root", "child") == 3
    operation()
    assert len(scans) == 4


@pytest.mark.parametrize("error", [ValueError("bad evidence"), TimeoutError("deadline"), OSError("identity unreadable")])
def test_mandatory_snapshot_errors_are_not_cache_fallback(monkeypatch, error):
    calls = []

    def snapshot(*args):
        raise error
    monkeypatch.setattr(audit, "_snapshot", snapshot)

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return "must not run"

    with pytest.raises(type(error), match=str(error)):
        inspect(object(), ".", "root", "child")
    assert not calls


@pytest.mark.parametrize("error", [PermissionError("optional log"), TimeoutError("deadline")])
def test_only_optional_tree_io_unavailability_falls_back(tmp_path, monkeypatch, error):
    from tests.service.test_tpe_delivery_authority import lineage

    repository, ids = lineage(tmp_path)
    calls = []

    def tree(*args):
        raise error
    monkeypatch.setattr(audit, "_tree", tree)

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        raise ValueError("required model is invalid")

    expected = "deadline" if isinstance(error, TimeoutError) else "required model is invalid"
    with pytest.raises(TimeoutError if isinstance(error, TimeoutError) else ValueError, match=expected):
        inspect(repository, tmp_path, ids[-2], ids[-1])
    assert len(calls) == (0 if isinstance(error, TimeoutError) else 1)


def test_nested_fallback_discards_other_proofs_and_still_checks_cancellation(monkeypatch):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    def snapshot(repository, root, child_id, token):
        if child_id == "uncacheable":
            raise audit._CacheUnavailable("optional guard unavailable")
        return "same"
    monkeypatch.setattr(audit, "_snapshot", snapshot)
    calls = []

    @audit.reuse_delivery_evidence
    def inspect(*args, **kwargs):
        calls.append(1)
        return len(calls)

    @audit.audit_scope
    def operation():
        repository, token = object(), CancellationToken()
        assert inspect(repository, ".", "root", "child") == 1
        assert inspect(repository, ".", "root", "child") == 1
        assert inspect(repository, ".", "root", "uncacheable") == 2
        assert inspect(repository, ".", "root", "child") == 3
        token.request("cancel full verification")
        with pytest.raises(CancellationRequested):
            inspect(repository, ".", "root", "child", cancellation_token=token)
        assert len(calls) == 3
    operation()
