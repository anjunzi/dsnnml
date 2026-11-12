"""Real SQLite ancestry/CAS checks; these do not establish numerical recovery."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import (
    AuthorityChangedError,
    ProductionOrderRepository,
    ReadOnlyRunRepository,
)
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from tests.service.test_tpe_retry_registration import child, root


def lineage(tmp_path, count=3):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    ids = [source["run"]["job_id"]]
    for index in range(1, count):
        target = child(source, str(index))
        repository.reserve_retry(source=source, initial_run=target)
        repository.upsert_run({**target, "status": "running" if index == count - 1 else "failed"})
        source = repository.get_run_with_order(target["job_id"])
        ids.append(target["job_id"])
    return repository, ids


@pytest.mark.parametrize("count", [3, 12])
def test_pins_entire_lineage_oldest_first_without_writes(tmp_path, count):
    repository, ids = lineage(tmp_path, count)
    readonly = ReadOnlyRunRepository(repository.db_path)
    before = tuple(repository.get_run_with_order(value) for value in ids)
    assert capture_delivery_authorities(readonly, before[-1]) == before
    check_delivery_authorities(readonly, before)
    assert tuple(repository.get_run_with_order(value) for value in ids) == before


@pytest.mark.parametrize("index", [0, 1, 2])
def test_any_ancestor_change_rejects_recheck_and_real_transaction(tmp_path, index):
    repository, ids = lineage(tmp_path)
    observed = capture_delivery_authorities(repository, repository.get_run_with_order(ids[-1]))
    repository.upsert_run({**repository.get_run(ids[index]), "status": "canceled"})
    with pytest.raises(AuthorityChangedError):
        check_delivery_authorities(repository, observed)
    with pytest.raises(AuthorityChangedError):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, observed)


@pytest.mark.parametrize("fault", ["skip", "cycle", "missing", "root", "attempt", "device", "status", "order"])
def test_invalid_ancestry_is_not_a_snapshot(tmp_path, fault):
    repository, ids = lineage(tmp_path)
    index = 1
    changes = {"skip": {"source_job_id": ids[0]}, "cycle": {"source_job_id": ids[2]},
               "missing": {"source_job_id": "absent"}, "root": {"root_job_id": "other"},
               "attempt": {"attempt": True}, "device": {"device": "cuda"},
               "status": {"status": "succeeded"}, "order": {"order_id": "other"}}
    if fault == "skip":
        index = 2
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run(ids[index]), **changes[fault]})
    with pytest.raises(ValueError):
        capture_delivery_authorities(repository, repository.get_run_with_order(ids[-1]))


def test_source_changes_during_capture_are_rejected(tmp_path):
    repository, ids = lineage(tmp_path)
    class ChangingReader:
        changed = False
        def get_run_with_order(self, run_id):
            record = repository.get_run_with_order(run_id)
            if run_id == ids[0] and not self.changed:
                self.changed = True
                repository.upsert_run({**repository.get_run(ids[0]), "status": "canceled"})
            return record
    with pytest.raises(AuthorityChangedError):
        capture_delivery_authorities(ChangingReader(), repository.get_run_with_order(ids[-1]))


def test_capture_and_recheck_remain_cancelable(tmp_path):
    repository, ids = lineage(tmp_path)
    before = repository.get_run_with_order(ids[-1])
    observed = capture_delivery_authorities(repository, before)
    token = CancellationToken()
    token.request("stop lineage inspection")
    with pytest.raises(CancellationRequested):
        capture_delivery_authorities(repository, before, cancellation_token=token)
    with pytest.raises(CancellationRequested):
        check_delivery_authorities(repository, observed, cancellation_token=token)
