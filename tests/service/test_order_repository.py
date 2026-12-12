from __future__ import annotations

import json
import sqlite3
import typing as _typing
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from dsnnml.service.order_repository import (
    OrderConflictError,
    ProductionOrderRepository,
    ReadOnlyRunRepository,
)


def _order(order_id: str = "po-001") -> _typing.Dict[str, object]:
    return {
        "order_id": order_id,
        "name": "组合代理模型",
        "recipe_snapshot": {"nodes": [], "edges": []},
    }


def _fingerprint(
    repository: ProductionOrderRepository,
    order: _typing.Dict[str, object],
) -> str:
    return repository.request_fingerprint(
        order,
        device="cpu",
        delivery_options={},
    )


@pytest.mark.parametrize("operation", ["read", "reserve", "rollback"])
def test_order_operations_release_connections_without_garbage_collection(tmp_path, monkeypatch, operation):
    repository = ProductionOrderRepository(tmp_path)
    connect = sqlite3.connect
    opened = []

    def observe(*args, **kwargs):
        connection = connect(*args, **kwargs)
        # Keep the actual SQLite connections alive so GC cannot mask a missing close.
        opened.append(connection)
        return connection

    if operation == "rollback":
        with closing(connect(repository.db_path)) as connection, connection:
            connection.execute(
                "CREATE TRIGGER fail_run BEFORE INSERT ON training_runs "
                "BEGIN SELECT RAISE(ABORT, 'test rejected run'); END"
            )
    order = _order()
    initial = {"job_id": "job-owned", "order_id": order["order_id"], "status": "pending"}
    request = dict(order=order, job_id=initial["job_id"], initial_run=initial,
                   request_fingerprint=_fingerprint(repository, order), idempotency_key="owned")

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", observe)
        try:
            if operation == "read":
                assert repository.list_runs() == []
            elif operation == "reserve":
                assert repository.reserve(**request)[1] is False
                assert repository.get_run(initial["job_id"]) == initial
            else:
                with pytest.raises(sqlite3.IntegrityError, match="test rejected run"):
                    repository.reserve(**request)
                assert repository.list() == repository.list_runs() == []
            assert opened
            for connection in opened:
                with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                    connection.execute("SELECT 1")
        finally:
            for connection in opened:
                connection.close()


def test_run_readers_see_committed_state_during_another_write(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    observer = ReadOnlyRunRepository(repository.db_path)
    order = _order()
    initial = {"job_id": "job-owned", "order_id": order["order_id"], "status": "pending"}
    repository.reserve(order=order, job_id=initial["job_id"], initial_run=initial,
                       request_fingerprint=_fingerprint(repository, order), idempotency_key=None)
    updated = {**initial, "status": "running"}
    with closing(sqlite3.connect(repository.db_path)) as writer, writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                       (json.dumps(updated), initial["job_id"]))
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(reader.get_run_with_order, initial["job_id"])
                       for reader in (repository, observer)]
            assert [result.result(timeout=5) for result in results] == [{"run": initial, "order": order}] * 2
    assert observer.get_run_with_order(initial["job_id"]) == {"run": updated, "order": order}


def test_sqlite_schema_and_run_roundtrip(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    record, replayed = repository.reserve(
        order=order,
        job_id="job-001",
        request_fingerprint=_fingerprint(repository, order),
        idempotency_key="submit-001",
    )
    repository.upsert_run(
        {
            "job_id": "job-001",
            "order_id": "po-001",
            "status": "pending",
            "submitted_at": "2026-07-26T00:00:00Z",
        }
    )

    assert replayed is False
    assert record["latest_job_id"] == "job-001"
    assert repository.get_run("job-001")["status"] == "pending"
    assert repository.get("po-001")["job_ids"] == ["job-001"]
    assert repository.list_runs()[0]["job_id"] == "job-001"

    with sqlite3.connect(repository.db_path) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    assert version == 1


def test_order_and_initial_run_commit_together(tmp_path, monkeypatch):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    initial_run = {
        "job_id": "initial-run",
        "order_id": order["order_id"],
        "status": "pending",
        "submitted_at": "2026-09-09T00:00:00Z",
    }
    request = dict(
        order=order,
        job_id=initial_run["job_id"],
        request_fingerprint=_fingerprint(repository, order),
        idempotency_key="atomic-admission",
        initial_run=initial_run,
    )
    with monkeypatch.context() as patch:

        def fail_run_insert(*_args):
            raise sqlite3.OperationalError("interrupted run insert")

        patch.setattr(repository, "_upsert_run", fail_run_insert)
        with pytest.raises(sqlite3.OperationalError, match="interrupted"):
            repository.reserve(**request)
    assert repository.list() == []
    assert repository.list_runs() == []

    record, replayed = repository.reserve(**request)
    assert replayed is False
    assert record["job_ids"] == [initial_run["job_id"]]
    assert repository.get_run(initial_run["job_id"]) == initial_run


@pytest.mark.parametrize("field", ["linux_search_retry_claim", "tpe_selection_settlement"])
def test_initial_run_cannot_supply_linux_retry_authority(tmp_path, field):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    with pytest.raises(ValueError, match='service owner'):
        repository.reserve(order=order, job_id='initial', request_fingerprint=_fingerprint(repository, order),
            idempotency_key=None, initial_run={"job_id": "initial", "order_id": order["order_id"], "status": "pending",
                                              field: {"contract": "forged"}})
    assert repository.list() == [] and repository.list_runs() == []


def test_legacy_status_cannot_overwrite_authoritative_run(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    job_dir = tmp_path / "persisted-run"
    job_dir.mkdir()
    stale = {"job_id": job_dir.name, "status": "pending"}
    (job_dir / "status.json").write_text(json.dumps(stale), encoding="utf-8")
    repository.upsert_run({**stale, "status": "failed", "error": "admission failed"})

    restarted = ProductionOrderRepository(tmp_path)
    assert restarted.get_run(job_dir.name)["status"] == "failed"
    assert restarted.get_run(job_dir.name)["error"] == "admission failed"


@pytest.mark.parametrize(
    "changed",
    [
        {"job_id": "different-run"},
        {"order_id": "different-order"},
        {"status": "succeeded"},
    ],
)
def test_initial_run_identity_must_match_reservation(tmp_path, changed):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    initial_run = {"job_id": "initial-run", "order_id": order["order_id"], "status": "pending"}
    initial_run.update(changed)
    with pytest.raises(ValueError, match="initial_run"):
        repository.reserve(
            order=order,
            job_id="initial-run",
            request_fingerprint=_fingerprint(repository, order),
            idempotency_key="identity",
            initial_run=initial_run,
        )
    assert repository.list() == []
    assert repository.list_runs() == []


def test_initial_run_cannot_overwrite_existing_run(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    original = {"job_id": "existing-run", "status": "succeeded"}
    repository.upsert_run(original)
    order = _order()
    with pytest.raises(OrderConflictError, match="job_id already exists"):
        repository.reserve(
            order=order,
            job_id=original["job_id"],
            request_fingerprint=_fingerprint(repository, order),
            idempotency_key="collision",
            initial_run={**original, "order_id": order["order_id"], "status": "pending"},
        )
    assert repository.list() == []
    assert repository.get_run(original["job_id"]) == original


def test_historical_json_is_not_imported(tmp_path):
    run_dir = tmp_path / "historical"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(
        json.dumps({"job_id": "historical", "status": "failed"}), encoding="utf-8"
    )
    repository = ProductionOrderRepository(tmp_path)
    assert repository.get_run("historical") is None


def test_run_ordering_compares_legacy_utc_and_beijing_by_instant(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    for job_id, submitted_at in (
        ("job-later", "2026-08-12T16:51:26+08:00"),
        ("job-legacy", "2026-08-12T08:51:25Z"),
        ("job-same", "2026-08-12T16:51:25+08:00"),
    ):
        repository.upsert_run(
            {
                "job_id": job_id,
                "status": "pending",
                "submitted_at": submitted_at,
            }
        )

    assert [run["job_id"] for run in repository.list_runs()] == [
        "job-legacy",
        "job-same",
        "job-later",
    ]


def test_concurrent_idempotent_reservation_creates_one_order(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    order = _order("po-concurrent")
    fingerprint = _fingerprint(repository, order)

    def reserve(index: int):
        return repository.reserve(
            order=order,
            job_id=f"job-{index:03d}",
            request_fingerprint=fingerprint,
            idempotency_key="same-submit",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(reserve, range(8)))

    assert sum(not replayed for _, replayed in results) == 1
    assert len(repository.list()) == 1
    assert len({record["latest_job_id"] for record, _ in results}) == 1


def test_idempotency_key_rejects_different_fingerprint(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    first_order = _order("po-first")
    repository.reserve(
        order=first_order,
        job_id="job-first",
        request_fingerprint=_fingerprint(repository, first_order),
        idempotency_key="reused-key",
    )

    with pytest.raises(OrderConflictError, match="different request"):
        repository.reserve(
            order=_order("po-second"),
            job_id="job-second",
            request_fingerprint="different-fingerprint",
            idempotency_key="reused-key",
        )
