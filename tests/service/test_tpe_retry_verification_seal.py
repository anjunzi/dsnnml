"""Protected verification cost commits, with simulated numerical plans."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_verification_cost import cost_fixture


@pytest.mark.parametrize("upper", [5., 150.])
def test_verification_seal_is_protected_idempotent_and_not_dispatch(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch, upper)
    before, snapshot = repo.get_run(root.name), _files(root)
    repo.upsert_run({**before, supervision.SUCCESS: {"forged": True}})
    assert supervision.SUCCESS not in repo.get_run(root.name)
    entry, reused = supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    assert not reused and entry["result"] == before[FIELD]
    assert entry["report"]["charged_seconds"] == 20. + upper
    assert entry["report"]["remaining_seconds"] == max(0., 100. - upper)
    assert entry["report"]["settlement_performed"] and not entry["dispatch_authorized"]
    assert supervision.seal_retry_verification_success(repo, request, order, owner.baseline) == (entry, True)
    for proposed in (before, {**before, supervision.SUCCESS: None}, {**before, supervision.SUCCESS: {"forged": True}}):
        repo.upsert_run(proposed)
        assert repo.get_run(root.name)[supervision.SUCCESS] == {"verification": entry}
    assert repo.get_run(root.name)[FIELD] == before[FIELD] and _files(root) == snapshot


@pytest.mark.parametrize("fault", ["source", "rollback", "cancel", "cancel_after_write"])
def test_seal_rejects_race_or_rolls_back_without_partial_ledger(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    original = supervision.inspect_retry_verification_cost
    if fault == "source":
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            repo.upsert_run({**repo.get_run("run"), "changed": True})
            return result
        monkeypatch.setattr(supervision, "inspect_retry_verification_cost", changed)
    elif fault == "rollback":
        upsert = repo._upsert_run
        def rollback(connection, value):
            upsert(connection, value)
            raise RuntimeError("injected ledger rollback")
        monkeypatch.setattr(repo, "_upsert_run", rollback)

    class CancelAt:
        def raise_if_requested(self, point):
            expected = "tpe_retry_verification_before_commit" if fault == "cancel_after_write" else "tpe_retry_verification_seal"
            if fault.startswith("cancel") and point == expected:
                raise CancellationRequested("cancel ledger commit", point)

    snapshot = _files(root)
    with pytest.raises((ValueError, RuntimeError, CancellationRequested)):
        supervision.seal_retry_verification_success(repo, request, order, owner.baseline, cancellation_token=CancelAt())
    assert supervision.SUCCESS not in repo.get_run(root.name) and _files(root) == snapshot


def test_changed_protected_ledger_cannot_replay(tmp_path, monkeypatch):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    run[supervision.SUCCESS]["verification"]["report"]["charged_seconds"] = 0.
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    with pytest.raises(ValueError, match="protected success ledger"):
        supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    assert repo.get_run(root.name) == run
