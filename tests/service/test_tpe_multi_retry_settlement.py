"""Vector settlement transaction isolation; mocked reports are not CPU proof."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_supervision as supervision
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


def setup(tmp_path, monkeypatch):
    repo, _, source = _source(tmp_path)
    run = child(source, "settle-vector")
    repo.reserve_retry(source=source, initial_run=run)
    _status(repo, tmp_path / run["job_id"], run, "running")
    ready = {"source_run_id": "run", "child_run_id": run["job_id"]}
    report = {"phase": "trials_completed", "charged_seconds": 30., "remaining_seconds": 90.,
              "reserved_epochs": 3, "settlement_performed": False, "recovery_authorized": False}
    monkeypatch.setattr(supervision, "inspect_multi_retry_settlement", lambda *a, **k: dict(report))
    return repo, run["job_id"], ready, report


def test_vector_bill_is_protected_idempotent_and_contract_isolated(tmp_path, monkeypatch):
    repo, target, ready, report = setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        supervision.settle_retry_supervision(repo, None, None, ready)
    saved, reused = supervision.settle_multi_retry_supervision(repo, None, None, ready)
    assert not reused and saved == {**report, "settlement_performed": True}
    assert supervision.settle_multi_retry_supervision(repo, None, None, ready) == (saved, True)
    before = repo.get_run(target)
    repo.upsert_run({**before, "tpe_supervised_settlement": {"forged": True}})
    assert repo.get_run(target) == before


@pytest.mark.parametrize("fault", ["source", "child", "rollback", "cancel"])
def test_vector_bill_checks_authority_and_rolls_back(tmp_path, monkeypatch, fault):
    repo, target, ready, report = setup(tmp_path, monkeypatch)
    if fault in {"source", "child"}:
        def changed(*args, **kwargs):
            key = "run" if fault == "source" else target
            repo.upsert_run({**repo.get_run(key), "changed": True})
            return dict(report)
        monkeypatch.setattr(supervision, "inspect_multi_retry_settlement", changed)
    elif fault == "rollback":
        original = repo._upsert_run
        def fail(connection, run):
            original(connection, run)
            raise OSError("owned vector settlement rollback")
        monkeypatch.setattr(repo, "_upsert_run", fail)

    class Cancel:
        def raise_if_requested(self, point):
            if fault == "cancel" and point == "tpe_supervision_before_commit":
                raise CancellationRequested("owned vector settlement cancellation", point)

    with pytest.raises((ValueError, OSError, CancellationRequested)):
        supervision.settle_multi_retry_supervision(repo, None, None, ready, cancellation_token=Cancel())
    assert "tpe_supervised_settlement" not in repo.get_run(target)
