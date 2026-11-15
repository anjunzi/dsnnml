"""Actual ancestry and bytes fence a transient historical reader; numerics mocked."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_completion as completion
from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service.tpe_completion import _FinalizationReader
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_queue import _pending
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("multi", [False, True], ids=["scalar", "vector"])
@pytest.mark.parametrize("fault", [None, "bytes", "exit_bytes", "authority", "binding", "error", "cancel", "timeout", "fallback"])
def test_historical_view_shares_bytes_only_inside_actual_authority_guard(tmp_path, monkeypatch, fault, multi):
    if multi:
        repository, _, source = _source(tmp_path)
    else:
        repository, root = _pending(tmp_path)
        source = _status(repository, root, repository.get_run(root.name), "failed")
    proposed = child(source, "view")
    repository.reserve_retry(source=source, initial_run=proposed)
    target = tmp_path / proposed["job_id"]
    record = _status(repository, target, proposed, "running")
    actual = capture_delivery_authorities(repository, record, _contract=MULTI_CONTRACT if multi else CONTRACT)
    frozen = copy.deepcopy(actual)
    frozen[-1]["run"]["status"] = "failed"
    stopped = [False]

    class Token:
        def raise_if_requested(self, point):
            if stopped[0]:
                raise CancellationRequested("view canceled", point) if fault == "cancel" else TimeoutError("view expired")

    token = Token()
    reader = _FinalizationReader(repository, actual, frozen, token)
    trees, calls = [], []
    reader_checks = []
    original_check = completion.check_delivery_authorities

    def check(*args, **kwargs):
        reader_checks.append(True)
        return original_check(*args, **kwargs)

    monkeypatch.setattr(completion, "check_delivery_authorities", check)
    original_tree = audit._tree

    def tree(*args, **kwargs):
        trees.append(args[0])
        return original_tree(*args, **kwargs)

    monkeypatch.setattr(audit, "_tree", tree)
    if fault == "fallback":
        monkeypatch.setattr(audit, "_MAX_ENTRIES", 0)

    reuse_read = audit.reuse_multi_delivery_read if multi else audit.reuse_delivery_evidence

    @reuse_read
    def nested(repo, *args, **kwargs):
        assert repo.get_run_with_order(target.name)["run"]["status"] == "failed"
        calls.append(True)
        return {"proof": [1]}

    def operation():
        nested(reader, tmp_path, "run", target.name, cancellation_token=token)
        if fault == "bytes":
            (target / "unexpected.bin").write_bytes(b"changed")
        elif fault == "authority":
            with repository._connect() as connection:
                repository._upsert_run(connection, {**source["run"], "error": "changed"})
        elif fault == "error":
            raise RuntimeError("incomplete proof")
        elif fault in {"cancel", "timeout"}:
            stopped[0] = True
        result = nested(reader, tmp_path, "run", target.name, cancellation_token=token)
        if fault == "exit_bytes":
            (target / "unexpected.bin").write_bytes(b"changed after last nested read")
        return result

    claimed = copy.deepcopy(actual)
    if fault == "binding":
        claimed[-1]["run"]["error"] = "stale"
    if fault and fault != "fallback":
        expected = {"error": RuntimeError, "cancel": CancellationRequested, "timeout": TimeoutError}.get(fault, ValueError)
        with pytest.raises(expected):
            audit.observe_historical_view(repository, tmp_path, target.name, reader, claimed, frozen, operation,
                                          cancellation_token=token, _multi=multi)
    else:
        assert audit.observe_historical_view(repository, tmp_path, target.name, reader, actual, frozen, operation,
                                             _multi=multi) == {"proof": [1]}
        if fault == "fallback":
            assert calls == [True, True], "unavailable guard must not reuse the first proof"
            assert len(reader_checks) == 2
        else:
            assert len(trees) == 4 and calls == [True]
            assert len(reader_checks) == len(frozen), "covered historical reads repeated full authority queries"
    assert audit._CURRENT.get() is None
    assert not audit.historical_view_is_guarded(reader)


def test_historical_view_guard_does_not_cross_thread_or_closed_scope():
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    view = object()

    @audit.audit_scope
    def operation():
        state = audit._CURRENT.get()[2]
        state["historical_views"] = [view]
        assert audit.historical_view_is_guarded(view)
        assert not audit.historical_view_is_guarded(object())
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(context.run, audit.historical_view_is_guarded, view).result()
        state["reuse"] = False
        assert not audit.historical_view_is_guarded(view)
        return context

    context = operation()
    assert not context.run(audit.historical_view_is_guarded, view)
