"""Vector repository registration only, not numerical recovery approval."""

import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_retry_authority import _inspect_retry_lineage
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_queue import pending
from tests.service.test_tpe_retry_registration import child


def _status(repository, root, run, status):
    """Synthetic lifecycle fixture, bypasses owning execution proof intentionally."""
    root.mkdir(exist_ok=True)
    changed = {**run, "status": status}
    with repository._connect() as connection:
        repository._upsert_run(connection, changed)
    (root / "order.json").write_bytes(_bytes(repository.get_run_with_order(run["job_id"])["order"]))
    (root / "status.json").write_bytes(_bytes(changed))
    return repository.get_run_with_order(run["job_id"])


def _source(tmp_path):
    repository, root = pending(tmp_path)
    source = _status(repository, root, repository.get_run("run"), "failed")
    return repository, root, source


def test_multi_registration_preserves_direct_multigeneration_and_no_branch(tmp_path):
    repository, root, source = _source(tmp_path)
    original = copy.deepcopy(source)
    for generation in range(2, 5):
        proposal = child(source, str(generation))
        actual, reused = repository.reserve_retry(source=source, initial_run=proposal)
        assert actual == proposal and not reused
        assert repository.reserve_retry(source=source, initial_run=proposal) == (proposal, True)
        assert not any(key.startswith("tpe_") for key in actual)
        directory = tmp_path / actual["job_id"]
        active = _status(repository, directory, actual, "running")
        files = _files(tmp_path)
        records = _inspect_retry_lineage(repository, tmp_path, source["run"]["job_id"], actual["job_id"],
                                         _contract=MULTI_CONTRACT)
        assert records == [source, active] and _files(tmp_path) == files
        lineage = capture_delivery_authorities(repository, active, _contract=MULTI_CONTRACT)
        assert len(lineage) == generation and lineage[0] == original
        for ancestor in (original, source):
            with pytest.raises(OrderConflictError):
                repository.reserve_retry(source=ancestor, initial_run=child(ancestor, "branch"))
        source = _status(repository, directory, actual, "failed")
    assert repository.get_run_with_order("run") == original


def test_multi_registration_competing_connections_choose_one(tmp_path):
    repository, _, source = _source(tmp_path)
    barrier = Barrier(2)

    def register(key):
        barrier.wait(timeout=10)
        try:
            return ProductionOrderRepository(tmp_path).reserve_retry(source=source, initial_run=child(source, key))[0]["job_id"]
        except OrderConflictError:
            return "conflict"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(register, key) for key in ("a", "b")]
        results = [future.result(timeout=15) for future in futures]
    assert results.count("conflict") == 1
    assert len(repository.get(source["order"]["order_id"])["job_ids"]) == 2


@pytest.mark.parametrize("fault", ["contract", "state", "budget", "stale", "insert"])
def test_multi_registration_rejects_claims_and_rolls_back(tmp_path, monkeypatch, fault):
    repository, _, source = _source(tmp_path)
    proposal = child(source, "one")
    if fault == "contract":
        proposal["internal_execution_contract"] = CONTRACT
    elif fault in {"state", "budget"}:
        proposal["tpe_completion" if fault == "state" else "tpe_delivery_reservation"] = {}
    elif fault == "stale":
        changed = {**source["run"], "error": "changed"}
        with repository._connect() as connection:
            repository._upsert_run(connection, changed)
    else:
        def fail(*args, **kwargs):
            raise OSError("injected registration failure")
        monkeypatch.setattr(repository, "_upsert_run", fail)
    before = repository.get(source["order"]["order_id"])
    with pytest.raises((ValueError, OrderConflictError, OSError)):
        repository.reserve_retry(source=source, initial_run=proposal)
    assert repository.get(source["order"]["order_id"]) == before
