"""Actual export/publication SQLite transactions; numerical reports are simulated."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import AuthorityChangedError, ProductionOrderRepository
from dsnnml.service.tpe_delivery_recovery_supervision import settle_recovery_export_supervision
from dsnnml.service.tpe_export_supervision import settle_export_supervision
from dsnnml.service.tpe_publication import settle_publication_supervision
from tests.service.test_tpe_retry_registration import child, root


@pytest.fixture(params=["exported", "published", "interrupted", "uncommitted", "failed",
                       "recovery_complete", "recovery_interrupted", "recovery_uncommitted",
                       "recovered_published", "recovered_interrupted", "recovered_uncommitted", "recovered_failed"])
def accounting(tmp_path, monkeypatch, request):
    mode = request.param
    publication_recovery = mode.startswith("recovered_")
    if publication_recovery:
        mode = mode[len("recovered_"):]
    recovery = mode.startswith("recovery_")
    if recovery:
        mode = mode[len("recovery_"):]
    repository = ProductionOrderRepository(tmp_path)
    record = root(repository)
    if recovery or publication_recovery:
        parent = child(record, "parent")
        repository.reserve_retry(source=record, initial_run=parent)
        repository.upsert_run({**parent, "status": "failed"})
        record = repository.get_run_with_order(parent["job_id"])
        target = child(record, "settlement")
        repository.reserve_retry(source=record, initial_run=target)
    else:
        target = record["run"]
    run_id = target["job_id"]
    repository.upsert_run({**target, "status": "running"})
    if publication_recovery:
        with repository._connect() as connection:
            repository._upsert_run(connection, {**repository.get_run(run_id), "tpe_recovery_export_settlement": {
                "version": "tpe-recovery-export-settlement-v1", "source_run_id": record["run"]["job_id"],
                "child_run_id": run_id, "phase": "exported", "settlement_performed": True}})
    node_request = SimpleNamespace(runtime=SimpleNamespace(run_id=run_id))
    report = {"phase": "commit_uncertain" if mode == "uncommitted" else mode, "charged_seconds": 23., "reserved_epochs": 2,
              "settlement_performed": False, "publication_authorized": False}
    field = "tpe_export_settlement" if mode == "exported" else "tpe_publication_settlement"
    inspector = ("dsnnml.service.tpe_export_supervision.inspect_export_settlement" if mode == "exported" else
                 "dsnnml.service.tpe_publication.inspect_publication_settlement")
    if recovery:
        field = "tpe_recovery_export_settlement"
        inspector = "dsnnml.service.tpe_delivery_recovery_supervision.inspect_recovery_export_settlement"
    def inspect(*args, **kwargs):
        if mode != "exported":
            assert kwargs["mode"] == mode
        return dict(report)
    monkeypatch.setattr(inspector, inspect)
    def settle(repo, cancellation_token=None):
        if recovery:
            return settle_recovery_export_supervision(repo, node_request, None, mode=mode, cancellation_token=cancellation_token)
        if mode == "exported":
            return settle_export_supervision(repo, node_request, None, cancellation_token=cancellation_token)
        return settle_publication_supervision(repo, node_request, None, mode=mode, cancellation_token=cancellation_token)
    return SimpleNamespace(repository=repository, report=report, settle=settle, inspector=inspector, field=field, run_id=run_id)


def test_settlement_rollback_then_idempotent_retry(accounting, monkeypatch):
    repository, report = accounting.repository, accounting.report
    before = repository.get_run(accounting.run_id)
    original = repository._upsert_run
    def fail(connection, info):
        original(connection, info)
        raise OSError("write before commit failed")
    with monkeypatch.context() as patches:
        patches.setattr(repository, "_upsert_run", fail)
        with pytest.raises(OSError):
            accounting.settle(repository)
    assert repository.get_run(accounting.run_id) == before
    saved, replayed = accounting.settle(repository)
    assert saved == {**report, "settlement_performed": True} and not replayed
    assert accounting.settle(repository) == (saved, True)


def test_settlement_competition_requires_loser_recheck(accounting, tmp_path, monkeypatch):
    repository, report = accounting.repository, accounting.report
    barrier = Barrier(2)
    def inspect(*args, **kwargs):
        barrier.wait(timeout=10)
        return dict(report)
    def settle(_):
        try:
            return accounting.settle(ProductionOrderRepository(tmp_path))
        except AuthorityChangedError:
            return None
    with monkeypatch.context() as patches:
        patches.setattr(accounting.inspector, inspect)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(settle, range(2)))
    assert sum(value is not None for value in results) == 1
    saved = repository.get_run(accounting.run_id)[accounting.field]
    assert accounting.settle(repository) == (saved, True)


def test_settlement_rejects_changed_authority(accounting, monkeypatch):
    repository, report = accounting.repository, accounting.report
    def inspect(*args, **kwargs):
        repository.upsert_run({**repository.get_run(accounting.run_id), "status": "canceled"})
        return dict(report)
    monkeypatch.setattr(accounting.inspector, inspect)
    with pytest.raises(AuthorityChangedError):
        accounting.settle(repository)
    assert accounting.field not in repository.get_run(accounting.run_id)


def test_settlement_canceled_before_commit(accounting):
    repository = accounting.repository
    token = CancellationToken()
    token.request("before export accounting transaction")
    with pytest.raises(CancellationRequested):
        accounting.settle(repository, cancellation_token=token)
    assert accounting.field not in repository.get_run(accounting.run_id)


def test_settlement_rejects_changed_source_authority(accounting, monkeypatch):
    repository = accounting.repository
    source_id = repository.get_run(accounting.run_id).get("source_job_id")
    if not source_id:
        pytest.skip("root export/publication has no separate source Run")
    def inspect(*args, **kwargs):
        repository.upsert_run({**repository.get_run(source_id), "status": "canceled"})
        return dict(accounting.report)
    monkeypatch.setattr(accounting.inspector, inspect)
    with pytest.raises(AuthorityChangedError):
        accounting.settle(repository)
    assert accounting.field not in repository.get_run(accounting.run_id)


def test_settlement_conflict_cannot_replace_bill(accounting):
    repository, report = accounting.repository, accounting.report
    saved, _ = accounting.settle(repository)
    report["charged_seconds"] = 0.
    with pytest.raises(ValueError, match="conflicts"):
        accounting.settle(repository)
    assert repository.get_run(accounting.run_id)[accounting.field] == saved


def test_settlement_pins_grandparent_not_only_direct_source(accounting, monkeypatch):
    repository = accounting.repository
    run = repository.get_run(accounting.run_id)
    if run["attempt"] < 3:
        pytest.skip("root export/publication has no grandparent")
    ancestor_id = run["root_job_id"]
    def inspect(*args, **kwargs):
        repository.upsert_run({**repository.get_run(ancestor_id), "status": "canceled"})
        return dict(accounting.report)
    monkeypatch.setattr(accounting.inspector, inspect)
    with pytest.raises(AuthorityChangedError):
        accounting.settle(repository)
    assert accounting.field not in repository.get_run(accounting.run_id)
