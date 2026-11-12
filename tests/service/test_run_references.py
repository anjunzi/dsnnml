"""Persisted declarations only: no training or artifact mutations."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.run_references import run_reference_report


@pytest.fixture
def repository(tmp_path):
    repository = ProductionOrderRepository(tmp_path / "jobs")
    repository.upsert_run({"job_id": "target", "status": "succeeded"})
    repository.upsert_run({"job_id": "retry", "status": "failed", "source_job_id": "target", "root_job_id": "target"})
    repository.reserve(order={"order_id": "reserved", "recipe_snapshot": {"nodes": [
        {"parameters": {"source_job_id": "target", "incremental": {"parent_job_id": "target"}}}]}},
        job_id="not-submitted", request_fingerprint="a" * 64, idempotency_key=None)
    return repository


def dump(repository):
    with sqlite3.connect(repository.db_path) as connection:
        return list(connection.iterdump())


def test_snapshot_finds_reserved_order_and_retry_without_writes(repository):
    before = dump(repository)
    result = run_reference_report("target", repository.db_path)
    assert result["status"] == "scanned", result
    assert result["scanned_records"] == 3 and len(result["references"]) == 4
    assert {entry["owner_kind"] for entry in result["references"]} == {"production_order", "run"}
    assert any(entry["json_pointer"] == "/recipe_snapshot/nodes/0/parameters/incremental/parent_job_id"
               for entry in result["references"])
    assert not result["cleanup_allowed"] and dump(repository) == before


def test_no_matches_is_not_permission(repository):
    result = run_reference_report("different", repository.db_path)
    assert result["status"] == "scanned" and not result["references"] and not result["cleanup_allowed"]


def test_orders_and_runs_share_one_snapshot(repository, monkeypatch):
    original = json.loads
    changed = []
    def parse(raw, *args, **kwargs):
        value = original(raw, *args, **kwargs)
        if isinstance(value, dict) and value.get("order_id") == "reserved" and not changed:
            changed.append(True)
            repository.upsert_run({"job_id": "late", "status": "failed", "source_job_id": "target"})
        return value
    monkeypatch.setattr(json, "loads", parse)
    first = run_reference_report("target", repository.db_path)
    assert changed and first["status"] == "scanned" and first["scanned_records"] == 3
    assert not any(item["owner_id"] == "late" for item in first["references"])
    second = run_reference_report("target", repository.db_path)
    assert second["status"] == "scanned"
    assert any(item["owner_id"] == "late" for item in second["references"])


@pytest.mark.parametrize("setting,value", [("MAX_ROWS", 1), ("MAX_BYTES", 1), ("MAX_RECORD_BYTES", 1),
    ("MAX_VALUES", 1), ("MAX_MATCHES", 1), ("MAX_SECONDS", 0)])
def test_scan_limits_never_report_complete(repository, monkeypatch, setting, value):
    import dsnnml.service.run_references as module
    monkeypatch.setattr(module, setting, value)
    result = run_reference_report("target", repository.db_path)
    assert result["status"] == "incomplete" and not result["cleanup_allowed"]


@pytest.mark.parametrize("payload", ["{broken", "[]", '{"parent_job_id": ["target"]}'])
def test_invalid_record_is_incomplete(repository, payload):
    with sqlite3.connect(repository.db_path) as connection:
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id='retry'", (payload,))
    assert run_reference_report("target", repository.db_path)["status"] == "incomplete"


def test_busy_and_missing_database_are_not_complete(repository, tmp_path):
    import dsnnml.service.run_references as module
    with module._SLOT:
        assert run_reference_report("target", repository.db_path)["status"] == "not_checked"
    assert run_reference_report("target", tmp_path / "absent.db")["status"] == "incomplete"
    assert not (tmp_path / "absent.db").exists()


def test_http_read_only_contract_and_missing_run(repository):
    with TestClient(create_app(jobs_dir=repository.jobs_dir)) as client:
        before = dump(repository)
        response = client.get("/jobs/target/references")
        assert response.status_code == 200 and response.json()["status"] == "scanned", response.text
        assert len(response.json()["references"]) == 4
        assert client.get("/jobs/absent/references").status_code == 404
        assert dump(repository) == before


def test_depth_budget_and_json_pointer_escaping(repository):
    nested = {"parent_job_id": "target"}
    for _ in range(34):
        nested = {"a": nested}
    repository.upsert_run({"job_id": "deep", "status": "failed", "extra": nested})
    assert run_reference_report("target", repository.db_path)["status"] == "incomplete"
    repository.upsert_run({"job_id": "deep", "status": "failed", "a/b~c": {"parent_job_id": "target"}})
    result = run_reference_report("target", repository.db_path)
    assert result["status"] == "scanned"
    assert any(item["json_pointer"] == "/a~1b~0c/parent_job_id" for item in result["references"])
