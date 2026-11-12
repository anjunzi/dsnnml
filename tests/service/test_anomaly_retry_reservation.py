"""Actual SQLite child/root atomic reservation, no dispatch or training."""

import hashlib

import pytest

from dsnnml.service.anomaly_preview_budget import (
    EXECUTION_FIELD,
    reserve_preview_budget,
    settle_preview_budget,
)
from dsnnml.service.order_repository import OrderConflictError, _fingerprint
from tests.service.test_anomaly_preview_budget import reserve, setup


def evidence(repo):
    reservation = reserve(repo)
    budget = settle_preview_budget(repo, reservation, elapsed_seconds=1, outcome="succeeded")
    return dict(budget=budget, source_progress_sha256="a" * 64, search_identity_sha256="b" * 64)


def child(key="one"):
    return dict(job_id="retry-" + hashlib.sha256(("root\0" + key).encode()).hexdigest()[:20],
        order_id="order", status="pending", source_job_id="root", root_job_id="root", attempt=2,
        device="cpu", delivery_options={}, retry_reason="test", retry_idempotency_key=key,
        retry_request_fingerprint=_fingerprint({"source_job_id": "root", "reason": "test"}))


def test_retry_and_root_claim_are_atomic_and_idempotent(tmp_path):
    repo = setup(tmp_path)
    proof = evidence(repo)
    initial = child()
    run, replayed = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=initial, anomaly_recovery=proof)
    assert not replayed and run["status"] == "pending"
    assert repo.get_run("root")[EXECUTION_FIELD] == run["anomaly_search_recovery"]
    repeated, replayed = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=initial, anomaly_recovery=proof)
    assert replayed and repeated == run
    with pytest.raises(OrderConflictError):
        repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child("other"), anomaly_recovery=proof)
    with pytest.raises(OrderConflictError, match="execution already reserved"):
        reserve_preview_budget(repo, [repo.get_run_with_order("root")], "root", "next", supervised_charge=6, seconds=1)
    assert repo.get_run(child("other")["job_id"]) is None


def test_child_insert_failure_rolls_back_root_claim(tmp_path, monkeypatch):
    repo = setup(tmp_path)
    proof = evidence(repo)
    original = repo._upsert_run
    def fail(connection, info):
        if info["job_id"] != "root":
            raise RuntimeError("injected insertion failure")
        return original(connection, info)
    monkeypatch.setattr(repo, "_upsert_run", fail)
    with pytest.raises(RuntimeError, match="insertion"):
        repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    assert repo.get_run("root").get(EXECUTION_FIELD) is None
    assert repo.get_run(child()["job_id"]) is None


def test_old_successful_preview_cannot_bypass_new_budget_state(tmp_path):
    repo = setup(tmp_path)
    proof = evidence(repo)
    operation = reserve(repo, operation="later")
    settle_preview_budget(repo, operation, elapsed_seconds=1, outcome="failed")
    with pytest.raises(OrderConflictError):
        repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    assert repo.get_run(child()["job_id"]) is None
