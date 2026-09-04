from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.order_repository import (
    OrderConflictError,
    ProductionOrderRepository,
)


def _order(order_id: str = "po-001") -> dict[str, object]:
    return {
        "order_id": order_id,
        "name": "组合代理模型",
        "recipe_snapshot": {"nodes": [], "edges": []},
    }


def _fingerprint(
    repository: ProductionOrderRepository,
    order: dict[str, object],
) -> str:
    return repository.request_fingerprint(
        order,
        config_path="configs/example.yaml",
        shared_defaults_path=None,
        device="cpu",
        overrides={},
    )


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


def test_legacy_json_is_imported_idempotently(tmp_path):
    order = _order("po-legacy")
    legacy_orders = tmp_path / "_orders"
    legacy_orders.mkdir()
    (legacy_orders / "po-legacy.json").write_text(
        json.dumps(
            {
                "order": order,
                "job_ids": ["job-legacy"],
                "latest_job_id": "job-legacy",
                "request_fingerprint": "legacy-fingerprint",
                "idempotency_key": "legacy-submit",
                "created_at": "2026-07-25T00:00:00Z",
                "updated_at": "2026-07-25T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    job_dir = tmp_path / "job-legacy"
    job_dir.mkdir()
    (job_dir / "status.json").write_text(
        json.dumps(
            {
                "job_id": "job-legacy",
                "order_id": "po-legacy",
                "status": "succeeded",
                "submitted_at": "2026-07-25T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    (job_dir / "order.json").write_text(json.dumps(order), encoding="utf-8")

    first = ProductionOrderRepository(tmp_path)
    second = ProductionOrderRepository(tmp_path)

    assert first.get("po-legacy")["job_ids"] == ["job-legacy"]
    assert second.get_run("job-legacy")["status"] == "succeeded"
    assert len(second.list()) == 1
    assert len(second.list_runs()) == 1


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
