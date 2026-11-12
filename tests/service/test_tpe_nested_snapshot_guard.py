"""Real lineage/byte guards around nested read-only proofs; numerics mocked."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_audit as audit


@pytest.mark.parametrize("fault", [None, "file", "authority", "identity", "error", "cancel", "timeout"])
def test_nested_proofs_share_only_covering_outer_byte_guard(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_cnn_execution
    from tests.service.test_tpe_multi_retry_registration import _source, _status
    from tests.service.test_tpe_retry_registration import child

    repository, _, source = _source(tmp_path)
    proposal = child(source, "nested-audit")
    repository.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repository, target, proposal, "running")
    payload = target / "probe.bin"
    payload.write_bytes(b"original")
    trees, calls = [], []
    real_tree = audit._tree
    stopped = [False]

    class Token:
        def raise_if_requested(self, point):
            if stopped[0]:
                raise (CancellationRequested("nested read", point) if fault == "cancel"
                       else TimeoutError("nested read deadline"))

    token = Token()

    def tree(*args, **kwargs):
        trees.append(args[0])
        return real_tree(*args, **kwargs)

    monkeypatch.setattr(audit, "_tree", tree)

    @audit.reuse_multi_delivery_read
    def inner(*args, **kwargs):
        calls.append(1)
        return {"numerics": [1]}

    @audit.reuse_multi_delivery_read
    def outer(repo, jobs, source_id, child_id, *, cancellation_token=None):
        first = inner(repo, jobs, source_id, child_id, cancellation_token=token)
        first["numerics"].append("caller edit")
        if fault == "file":
            payload.write_bytes(b"modified")
        elif fault == "authority":
            with repository._connect() as connection:
                repository._upsert_run(connection, {**source["run"], "error": "changed"})
        elif fault == "identity":
            original = tpe_cnn_execution.tpe_search_identity
            def changed(*args, **kwargs):
                identity, data = original(*args, **kwargs)
                return identity + "-changed", data
            monkeypatch.setattr(tpe_cnn_execution, "tpe_search_identity", changed)
        elif fault == "error":
            raise RuntimeError("proof failed")
        elif fault in {"cancel", "timeout"}:
            stopped[0] = True
        return inner(repo, jobs, source_id, child_id, cancellation_token=token)

    if fault is not None:
        expected = {"error": RuntimeError, "cancel": CancellationRequested, "timeout": TimeoutError}.get(fault, ValueError)
        with pytest.raises(expected):
            outer(repository, tmp_path, "run", target.name)
        assert audit._CURRENT.get() is None
        return
    assert outer(repository, tmp_path, "run", target.name) == {"numerics": [1]}
    assert len(calls) == 1
    assert len(trees) == 4, "nested proofs rescanned trees already covered by the outer guard"
    assert audit._CURRENT.get() is None
    outer(repository, tmp_path, "run", target.name)
    assert len(calls) == 2 and len(trees) == 8


@pytest.mark.parametrize("isolation", ["repository", "descendant"])
def test_nested_snapshot_does_not_cover_unrelated_reads(tmp_path, monkeypatch, isolation):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from tests.service.test_tpe_multi_retry_registration import _source, _status
    from tests.service.test_tpe_retry_registration import child

    repository, _, source = _source(tmp_path)
    proposal = child(source, "inner")
    repository.reserve_retry(source=source, initial_run=proposal)
    _status(repository, tmp_path / proposal["job_id"], proposal, "running")
    other = (ReadOnlyRunRepository(tmp_path / "control_plane.sqlite3")
             if isolation == "repository" else repository)
    target = proposal["job_id"]
    trees = []
    original = audit._tree

    def tree(*args, **kwargs):
        trees.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(audit, "_tree", tree)

    @audit.reuse_multi_delivery_read
    def inner(*args, **kwargs):
        return {"numerics": True}

    @audit.reuse_multi_delivery_read
    def outer(*args, **kwargs):
        inner(other, tmp_path, "run", target)
        return inner(other, tmp_path, "run", target)

    outer_id = target if isolation == "repository" else "run"
    assert outer(repository, tmp_path, "run", outer_id) == {"numerics": True}
    assert len(trees) == (12 if isolation == "repository" else 10), "unrelated reader borrowed the outer snapshot"
    assert audit._CURRENT.get() is None
