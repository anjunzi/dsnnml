"""Registration transactions with synthetic evidence, not numerical/OS proof."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier

import pytest

from dsnnml.service.cnn_control_budget import _digest
from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_retry_claim import FIELD
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_cnn_control_config import configured


def fixture(tmp_path, monkeypatch):
    order, _, _, _ = configured(tmp_path, monkeypatch)
    plan = plan_order_control(order, device="cpu").plan
    repo = ProductionOrderRepository(tmp_path / "jobs")
    repo.reserve(order=order, job_id="root", request_fingerprint="fixture", idempotency_key=None)
    run = {"job_id": "root", "root_job_id": "root", "attempt": 1, "order_id": order["order_id"],
        "device": "cpu", "status": "failed", "delivery_options": {}}
    repo.upsert_run(run)
    record = repo.get_run_with_order("root")
    source = {"source_run_id": "root", "root_run_id": "root", "training_ready": False,
        "source_record_sha256": _digest(record), "lineage_sha256": _digest([record]),
        "plan_sha256": plan.sha256, "remaining_ms": 1234}
    numerical = {"source_run_id": "root", "source_record_sha256": _digest(record),
        "training_ready": False, "numerical_status": "verified", "control_stopped": False,
        "completed_epoch": 2, "total_epochs": 3, "checkpoint_sha256": "a" * 64, "manifest_sha256": "b" * 64}
    evidence = {"source": source, "numerical": numerical, "dispatch_authorized": False, "recovery_mode": "resume_training"}
    def pending(key):
        return {**run, "job_id": "retry-" + hashlib.sha256(("root\0" + key).encode()).hexdigest()[:20],
            "source_job_id": "root", "attempt": 2, "status": "pending", "retry_reason": "",
            "retry_idempotency_key": key, "retry_request_fingerprint": _digest({"source_job_id": "root", "reason": ""})}
    return repo, record, evidence, pending


def test_claim_survives_status_writes_restart_and_same_key_replay(tmp_path, monkeypatch):
    repo, record, evidence, pending = fixture(tmp_path, monkeypatch)
    initial = pending("one")
    registered, replay = repo.reserve_retry(source=record, initial_run=initial, control_recovery=evidence)
    assert not replay and registered[FIELD]["dispatch_authorized"] is False
    assert registered[FIELD]["manifest_sha256"] == "b" * 64
    assert repo.get_run_with_order("root") == record  # no budget reservation on registration
    repo.upsert_run({**initial, "status": "running", FIELD: {"forged": True}})
    reopened = ProductionOrderRepository(repo.jobs_dir)
    assert reopened.get_run(initial["job_id"])[FIELD] == registered[FIELD]
    existing, replay = reopened.reserve_retry(source=record, initial_run=initial, control_recovery=evidence)
    assert replay and existing["status"] == "running"
    changed = deepcopy(evidence)
    changed["numerical"]["manifest_sha256"] = "c" * 64
    with pytest.raises(OrderConflictError):
        reopened.reserve_retry(source=record, initial_run=initial, control_recovery=changed)
    repo.upsert_run({**initial, "job_id": "injected", FIELD: registered[FIELD]})
    assert FIELD not in repo.get_run("injected")


def test_concurrent_different_keys_register_only_one_branch(tmp_path, monkeypatch):
    repo, record, evidence, pending = fixture(tmp_path, monkeypatch)
    barrier = Barrier(2)
    def register(key):
        peer = ProductionOrderRepository(repo.jobs_dir)
        barrier.wait(timeout=10)
        try:
            return peer.reserve_retry(source=record, initial_run=pending(key), control_recovery=evidence)[0]
        except OrderConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(register, ["one", "two"]))
    winners = [item for item in results if item is not None]
    assert len(winners) == 1
    repo.upsert_run({**winners[0], "status": "failed"})
    # A terminal flag alone cannot release an unknown execution's lineage.
    with pytest.raises(OrderConflictError, match="another registered attempt"):
        repo.reserve_retry(source=record, initial_run=pending("three"), control_recovery=evidence)
    assert repo.get_run_with_order("root") == record


@pytest.mark.parametrize("fault", ["missing", "injected", "source_hash", "lineage_hash", "checkpoint",
                                  "epoch_bool", "total_epochs", "exhausted", "mode", "ready"])
def test_invalid_claim_never_registers(tmp_path, monkeypatch, fault):
    repo, record, evidence, pending = fixture(tmp_path, monkeypatch)
    initial = pending("one")
    if fault == "missing":
        evidence = None
    elif fault == "injected":
        initial[FIELD] = {}
    elif fault in ("source_hash", "lineage_hash"):
        evidence["source"]["source_record_sha256" if fault == "source_hash" else "lineage_sha256"] = "f" * 64
    elif fault == "checkpoint":
        evidence["numerical"]["checkpoint_sha256"] = "not-a-sha"
    elif fault == "epoch_bool":
        evidence["numerical"]["completed_epoch"] = True
    elif fault == "total_epochs":
        evidence["numerical"]["total_epochs"] = 99
    elif fault == "exhausted":
        evidence["source"]["remaining_ms"] = 0
    elif fault == "mode":
        evidence["recovery_mode"] = "delivery_only"
    else:
        evidence["dispatch_authorized"] = True
    with pytest.raises(ValueError):
        repo.reserve_retry(source=record, initial_run=initial, control_recovery=evidence)
    assert repo.get_run(initial["job_id"]) is None
