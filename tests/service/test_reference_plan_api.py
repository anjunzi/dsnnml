"""Approved readonly HTTP seams; synthetic persisted records, no dispatched training."""

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_run_references import dump
from tests.service.test_cnn_temporal_artifacts import case as case


@pytest.fixture
def registered_case(case):
    root = case["root"]
    with TestClient(create_app(jobs_dir=root.parent)) as client:
        repository = client.app.state.manager._orders
        source_info, source_order = case["source_lookup"]("source-run")
        source_order["order_id"] = "source-order"
        (root.parent / "source-run/order.json").write_text(json.dumps(source_order))
        case["order"]["order_id"] = "target-order"
        case["info"]["order_id"] = "target-order"
        for info, order in ((source_info, source_order), (case["info"], case["order"])):
            repository.reserve(order=order, job_id=info["job_id"], request_fingerprint="a" * 64, idempotency_key=None)
            repository.upsert_run(info)
        yield client, repository, root


@contextmanager
def service(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        repository = ProductionOrderRepository(tmp_path / "jobs")
        repository.upsert_run({"job_id": "target", "status": "succeeded"})
        yield client, repository


def test_http_observes_committed_active_and_reserved_references(tmp_path):
    with service(tmp_path) as (client, repository):
        repository.upsert_run({"job_id": "active", "status": "running", "resume_source_run_id": "target"})
        repository.upsert_run({"job_id": "queued", "status": "pending", "source_job_id": "target"})
        repository.reserve(order={"order_id": "reserved", "source_job_id": "target"}, job_id="not-dispatched",
                           request_fingerprint="a" * 64, idempotency_key=None)
        before = dump(repository)
        response = client.get("/jobs/target/references")
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "scanned", report
        owners = {row["owner_id"]: row for row in report["references"]}
        assert set(owners) == {"active", "queued", "reserved"}
        assert owners["active"]["owner_status"] == "running"
        assert owners["queued"]["owner_status"] == "pending"
        assert owners["reserved"]["owner_job_id"] == "not-dispatched"
        assert owners["reserved"]["owner_status"] == "reserved_without_run"
        assert not report["cleanup_allowed"] and dump(repository) == before


def test_http_plan_retains_delivery_and_recovery_groups_without_execution(registered_case):
    client, repository, root = registered_case
    repository.upsert_run({"job_id": "using", "status": "running", "source_job_id": root.name})
    before_db = dump(repository)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "blocked" and not report["cleanup_allowed"] and not report["execution_supported"]
    plan = report["retention_plan"]
    assert plan["kind"] == "read_only_retention" and not plan["isolation_supported"]
    assert plan["reference_status_counts"] == {"running": 1}
    assert {g["role"] for g in plan["groups"]} >= {"training_recovery", "internal_delivery", "published_delivery", "unknown_files"}
    assert all(g["decision"] == "retain" for g in plan["groups"])
    assert "actions" not in report and "plan_id" not in report and str(root) not in response.text
    assert dump(repository) == before_db and {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_http_plan_detects_authority_change_during_file_read(registered_case, monkeypatch):
    client, repository, root = registered_case
    original = Path.open
    changed = []
    def open_file(path, *args, **kwargs):
        if path == root / "cnn_temporal_publication.json" and args and args[0] == "rb" and not changed:
            info = repository.get_run(root.name)
            info["status"] = "failed"
            repository.upsert_run(info)
            changed.append(dump(repository))
        return original(path, *args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(Path, "open", open_file)
        response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
    assert changed and response.status_code == 200, response.text
    report = response.json()
    assert "OBSERVATION_CHANGED" in {b["code"] for b in report["blockers"]}
    assert report["retention_plan"] is None
    assert not report["observations_atomic"] and not report["cleanup_allowed"]
    assert dump(repository) == changed[0]


def test_http_reports_middle_recovery_ancestor_and_queued_descendant(tmp_path):
    with service(tmp_path) as (client, repository):
        repository.upsert_run({"job_id": "middle", "status": "failed", "source_job_id": "target"})
        repository.upsert_run({"job_id": "latest", "status": "pending", "source_job_id": "middle"})
        before = dump(repository)
        report = client.get("/jobs/target/references").json()
        assert report["status"] == "scanned", report
        assert [r["owner_id"] for r in report["references"]] == ["middle"]
        assert report["indirect_references"] == [{"owner_job_id": "latest", "owner_status": "pending",
            "target_job_id": "target", "distance": 2, "chain": ["latest", "middle", "target"]}]
        assert report["target_status"] == "succeeded"
        assert not report["cleanup_allowed"] and dump(repository) == before


@pytest.mark.parametrize("read_number", [1, 2])
def test_new_reference_during_either_file_observation_invalidates_plan(registered_case, monkeypatch, read_number):
    client, repository, root = registered_case
    original, reads, changed = Path.open, [], []
    def open_file(path, *args, **kwargs):
        if path == root / "cnn_temporal_publication.json" and args and args[0] == "rb":
            reads.append(True)
            if len(reads) == read_number:
                repository.upsert_run({"job_id": "new-reader", "status": "pending", "source_job_id": root.name})
                changed.append(dump(repository))
        return original(path, *args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(Path, "open", open_file)
        response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
    report = response.json()
    assert changed and response.status_code == 200
    assert "OBSERVATION_CHANGED" in {b["code"] for b in report["blockers"]}
    assert report["retention_plan"] is None and not report["cleanup_allowed"]
    assert dump(repository) == changed[0]


@pytest.mark.parametrize("state", ["pending", "running", "canceling", "failed", "canceled", "succeeded", "unrecognized"])
def test_all_committed_states_retained_and_deduplicated(registered_case, state):
    client, repository, root = registered_case
    repository.reserve(order={"order_id": "reader-order", "source_job_id": root.name}, job_id="reader",
                       request_fingerprint="a" * 64, idempotency_key=None)
    repository.upsert_run({"job_id": "reader", "status": state, "source_job_id": root.name, "root_run_id": root.name})
    before = dump(repository)
    report = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview").json()
    expected = state if state != "unrecognized" else "unknown"
    assert report["retention_plan"]["reference_status_counts"] == {expected: 1}
    assert not report["cleanup_allowed"] and not report["execution_supported"]
    assert dump(repository) == before


@pytest.mark.parametrize("field", ["source_job_id", "parent_job_id", "root_job_id", "resume_source_job_id",
                                  "source_run_id", "root_run_id", "resume_source_run_id"])
def test_known_reference_fields_are_observed_via_http(tmp_path, field):
    with service(tmp_path) as (client, repository):
        repository.upsert_run({"job_id": "reader", "status": "running", "metadata": {field: "target"}})
        report = client.get("/jobs/target/references").json()
        assert report["status"] == "scanned" and len(report["references"]) == 1
        assert report["references"][0]["field"] == field
        assert report["references"][0]["json_pointer"] == "/metadata/" + field


def test_cycles_duplicates_missing_ancestor_and_depth_bound(tmp_path):
    with service(tmp_path) as (client, repository):
        repository.upsert_run({"job_id": "target", "status": "succeeded", "source_job_id": "middle"})
        repository.upsert_run({"job_id": "middle", "status": "failed", "source_job_id": "target", "root_job_id": "target"})
        repository.upsert_run({"job_id": "leaf", "status": "pending", "source_job_id": "middle"})
        report = client.get("/jobs/target/references").json()
        assert report["status"] == "scanned" and len(report["indirect_references"]) == 1
        assert report["indirect_references"][0]["chain"] == ["leaf", "middle", "target"]
        repository.upsert_run({"job_id": "missing-reader", "status": "failed", "source_job_id": "missing"})
        report = client.get("/jobs/target/references").json()
        assert report["status"] == "incomplete" and report["issues"][0]["code"] == "REFERENCE_TARGET_UNRESOLVED"
        for index in range(65):
            repository.upsert_run({"job_id": "chain-%s" % index, "status": "failed",
                                   "source_job_id": "target" if index == 0 else "chain-%s" % (index - 1)})
        report = client.get("/jobs/target/references").json()
        assert report["status"] == "incomplete" and report["issues"][0]["code"] == "REFERENCE_SCAN_LIMIT"
        assert not report["cleanup_allowed"]


def test_unavailable_authority_never_uses_cache_or_repairs_database(registered_case, monkeypatch):
    client, repository, root = registered_case
    before = dump(repository)
    original = sqlite3.connect
    def connect(*args, **kwargs):
        if "mode=ro" in str(args[0]):
            raise sqlite3.OperationalError("injected private storage failure")
        return original(*args, **kwargs)
    with monkeypatch.context() as fault:
        fault.setattr(sqlite3, "connect", connect)
        response = client.post(f"/jobs/{root.name}/cnn-temporal-cleanup/preview")
    report = response.json()
    assert response.status_code == 200 and report["retention_plan"] is None
    assert "AUTHORITY_UNAVAILABLE" in {b["code"] for b in report["blockers"]}
    assert "private storage" not in response.text and dump(repository) == before
