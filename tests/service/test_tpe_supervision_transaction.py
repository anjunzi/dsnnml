"""Real SQLite settlement isolation; mocked reports are not numerical approval."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import AuthorityChangedError, ProductionOrderRepository
from dsnnml.service.tpe_retry_supervision import settle_retry_supervision
from tests.service.test_tpe_retry_registration import child, root

FIELD = "tpe_supervised_settlement"


def setup(tmp_path, monkeypatch):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    target = child(source, "settlement")
    repository.reserve_retry(source=source, initial_run=target)
    target["status"] = "running"
    repository.upsert_run(target)
    prepared = {"source_run_id": "root", "child_run_id": target["job_id"]}
    report = {"phase": "interrupted", "charged_seconds": 23., "reserved_epochs": 3,
              "settlement_performed": False, "recovery_authorized": False}
    # Only transaction mechanics: real worker evidence is covered separately.
    monkeypatch.setattr("dsnnml.service.tpe_retry_supervision.inspect_retry_settlement",
                        lambda *a, **k: dict(report))
    return repository, target, prepared, report


def test_write_then_exception_rolls_back_without_losing_retryability(tmp_path, monkeypatch):
    repository, target, prepared, report = setup(tmp_path, monkeypatch)
    original = repository._upsert_run
    def fail(connection, info):
        original(connection, info)
        raise OSError("settlement write failed before commit")
    with monkeypatch.context() as patches:
        patches.setattr(repository, "_upsert_run", fail)
        with pytest.raises(OSError):
            settle_retry_supervision(repository, None, None, prepared)
    assert repository.get_run(target["job_id"]) == target
    saved, replayed = settle_retry_supervision(repository, None, None, prepared)
    assert saved == {**report, "settlement_performed": True} and not replayed
    assert settle_retry_supervision(repository, None, None, prepared) == (saved, True)


def test_simultaneous_settlement_has_one_commit_then_explicit_recheck(tmp_path, monkeypatch):
    repository, target, prepared, report = setup(tmp_path, monkeypatch)
    barrier = Barrier(2)
    def inspect(*args, **kwargs):
        barrier.wait(timeout=10)
        return dict(report)
    def settle(_):
        try:
            return settle_retry_supervision(ProductionOrderRepository(tmp_path), None, None, prepared)
        except AuthorityChangedError:
            return None
    with monkeypatch.context() as patches:
        patches.setattr("dsnnml.service.tpe_retry_supervision.inspect_retry_settlement", inspect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(settle, range(2)))
    assert sum(value is not None for value in results) == 1
    saved = repository.get_run(target["job_id"])[FIELD]
    assert saved == {**report, "settlement_performed": True}
    assert settle_retry_supervision(repository, None, None, prepared) == (saved, True)


@pytest.mark.parametrize("changed", ["root", "child"])
def test_authority_change_during_inspection_cannot_commit(tmp_path, monkeypatch, changed):
    repository, target, prepared, report = setup(tmp_path, monkeypatch)
    def inspect(*args, **kwargs):
        key = "root" if changed == "root" else target["job_id"]
        repository.upsert_run({**repository.get_run(key), "status": "canceled"})
        return dict(report)
    monkeypatch.setattr("dsnnml.service.tpe_retry_supervision.inspect_retry_settlement", inspect)
    with pytest.raises(AuthorityChangedError):
        settle_retry_supervision(repository, None, None, prepared)
    assert FIELD not in repository.get_run(target["job_id"])


def test_cancellation_before_transaction_has_no_settlement(tmp_path, monkeypatch):
    repository, target, prepared, _ = setup(tmp_path, monkeypatch)
    token = CancellationToken()
    token.request("stop before persistence")
    with pytest.raises(CancellationRequested):
        settle_retry_supervision(repository, None, None, prepared, cancellation_token=token)
    assert repository.get_run(target["job_id"]) == target


def test_conflicting_report_does_not_overwrite_committed_bill(tmp_path, monkeypatch):
    repository, target, prepared, report = setup(tmp_path, monkeypatch)
    saved, _ = settle_retry_supervision(repository, None, None, prepared)
    report["charged_seconds"] = 0.
    with pytest.raises(ValueError, match="conflicts"):
        settle_retry_supervision(repository, None, None, prepared)
    assert repository.get_run(target["job_id"])[FIELD] == saved


@pytest.mark.parametrize("changed", ["root", "parent", "child"])
def test_third_generation_settlement_pins_every_ancestor(tmp_path, monkeypatch, changed):
    repository, parent, _, report = setup(tmp_path, monkeypatch)
    repository.upsert_run({**parent, "status": "failed"})
    source = repository.get_run_with_order(parent["job_id"])
    target = child(source, "third-settlement")
    repository.reserve_retry(source=source, initial_run=target)
    target["status"] = "running"
    repository.upsert_run(target)
    prepared = {"source_run_id": parent["job_id"], "child_run_id": target["job_id"]}
    identifier = {"root": "root", "parent": parent["job_id"], "child": target["job_id"]}[changed]

    def inspect(*args, **kwargs):
        repository.upsert_run({**repository.get_run(identifier), "changed_after_proof": True})
        return dict(report)

    monkeypatch.setattr("dsnnml.service.tpe_retry_supervision.inspect_retry_settlement", inspect)
    with pytest.raises(AuthorityChangedError):
        settle_retry_supervision(repository, None, None, prepared)
    assert FIELD not in repository.get_run(target["job_id"])


def test_third_generation_settlement_commits_only_child_then_revalidates_replay(tmp_path, monkeypatch):
    repository, parent, _, report = setup(tmp_path, monkeypatch)
    repository.upsert_run({**parent, "status": "failed"})
    source = repository.get_run_with_order(parent["job_id"])
    target = child(source, "third-success")
    repository.reserve_retry(source=source, initial_run=target)
    target["status"] = "running"
    repository.upsert_run(target)
    prepared = {"source_run_id": parent["job_id"], "child_run_id": target["job_id"]}
    ancestors = [repository.get_run("root"), repository.get_run(parent["job_id"])]
    saved, replayed = settle_retry_supervision(repository, None, None, prepared)
    assert not replayed and saved == {**report, "settlement_performed": True}
    assert [repository.get_run("root"), repository.get_run(parent["job_id"])] == ancestors
    assert settle_retry_supervision(repository, None, None, prepared) == (saved, True)


@pytest.mark.parametrize("replay", [False, True])
def test_cancellation_inside_transaction_preserves_prior_bill(tmp_path, monkeypatch, replay):
    repository, target, prepared, _ = setup(tmp_path, monkeypatch)
    if replay:
        settle_retry_supervision(repository, None, None, prepared)
    before = repository.get_run(target["job_id"])

    class CancelAtCommit:
        def raise_if_requested(self, point):
            if point == "tpe_supervision_before_commit":
                raise CancellationRequested("cancel settlement commit", point)

    with pytest.raises(CancellationRequested):
        settle_retry_supervision(repository, None, None, prepared, cancellation_token=CancelAtCommit())
    assert repository.get_run(target["job_id"]) == before
