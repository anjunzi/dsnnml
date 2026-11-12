"""Ledger arithmetic/transactions only; settled test records are not OS evidence."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.cnn_control_budget import FIELD, reserve_remaining_control_budget
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError
from tests.service.test_cnn_control_budget import reserve, setup


def source(tmp_path, charged=1251):
    repo, plan = setup(tmp_path)
    reserve(repo, plan, seconds=2, total=2)
    record = repo.get_run("root")
    ledger = record[FIELD]
    ledger["operations"]["op.1"].update(state="settled", charged_ms=charged, receipt_sha256="b" * 64)
    ledger.update(charged_ms=charged, active=None)
    record["status"] = "failed"
    with repo._connect() as connection:
        repo._upsert_run(connection, record)  # trusted arithmetic fixture, not a stop receipt
    for identifier in ("retry-a", "retry-b"):
        repo.upsert_run({"job_id": identifier, "root_job_id": "root", "source_job_id": "root",
            "order_id": "order", "attempt": 2, "status": "pending"})
    return repo, plan


def remaining(repo, plan, attempt="retry-a", digest="a" * 64):
    return reserve_remaining_control_budget(repo, "root", attempt, plan,
        operation_id=attempt, request_sha256=digest)


def test_subsecond_remainder_is_exact_and_replay_does_not_reset(tmp_path):
    repo, plan = source(tmp_path)
    first = remaining(repo, plan)
    assert first["reserved_ms"] == 749 and first["dispatch_authorized"] is False
    assert repo.get_run("root")[FIELD]["charged_ms"] == 2000
    before = repo.get_run("root")
    second = remaining(repo, plan)
    assert second["replayed"] is True and second["reserved_ms"] == 749
    assert repo.get_run("root") == before
    with pytest.raises(OrderConflictError, match="idempotency"):
        remaining(repo, plan, digest="c" * 64)


@pytest.mark.parametrize("charged", [2000, 2001])
def test_exhausted_or_overshot_budget_is_not_refunded(tmp_path, charged):
    repo, plan = source(tmp_path, charged)
    before = repo.get_run("root")
    with pytest.raises(TimeoutError, match="exhausted"):
        remaining(repo, plan)
    assert repo.get_run("root") == before


def test_concurrent_remaining_claim_cannot_double_spend(tmp_path):
    repo, plan = source(tmp_path)
    def claim(identifier):
        try:
            return remaining(repo, plan, identifier)
        except (OrderConflictError, TimeoutError):
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ("retry-a", "retry-b")))
    assert sum(result is not None for result in results) == 1
    ledger = repo.get_run("root")[FIELD]
    assert ledger["charged_ms"] == 2000 and len(ledger["operations"]) == 2


def test_remaining_cannot_initialize_or_reset_root_budget(tmp_path):
    repo, plan = setup(tmp_path)
    repo.upsert_run({"job_id": "retry-a", "root_job_id": "root", "source_job_id": "root",
        "order_id": "order", "attempt": 2, "status": "pending"})
    with pytest.raises(OrderConflictError, match="existing root ledger"):
        remaining(repo, plan)
    with pytest.raises(ValueError, match="distinct retry"):
        remaining(repo, plan, "root")
    assert FIELD not in repo.get_run("root")


def test_next_generation_uses_same_total_and_old_replay_preserves_active_owner(tmp_path):
    repo, plan = source(tmp_path)
    first = remaining(repo, plan)
    root = repo.get_run("root")
    ledger = root[FIELD]
    ledger["operations"]["retry-a"].update(state="settled", charged_ms=741, receipt_sha256="d" * 64)
    ledger.update(charged_ms=1992, active=None)
    with repo._connect() as connection:
        repo._upsert_run(connection, root)
    parent = repo.get_run("retry-a")
    parent["status"] = "failed"
    repo.upsert_run(parent)
    repo.upsert_run({"job_id": "retry-c", "root_job_id": "root", "source_job_id": "retry-a",
        "order_id": "order", "attempt": 3, "status": "pending"})
    next_attempt = remaining(repo, plan, "retry-c")
    assert next_attempt["reserved_ms"] == 8
    before = repo.get_run("root")
    replay = remaining(repo, plan)
    assert replay["replayed"] and replay["reserved_ms"] == first["reserved_ms"] == 749
    assert repo.get_run("root") == before
    assert before[FIELD]["active"] == "retry-c" and before[FIELD]["charged_ms"] == 2000


def test_successful_attempt_can_replay_but_cannot_claim_new_allowance(tmp_path):
    repo, plan = source(tmp_path)
    first = remaining(repo, plan)
    run = repo.get_run("retry-a")
    run["status"] = "succeeded"
    repo.upsert_run(run)
    # Status alone does not settle/release the ledger's owner.
    before = repo.get_run("root")
    assert remaining(repo, plan)["reserved_ms"] == first["reserved_ms"]
    assert repo.get_run("root") == before
    with pytest.raises(OrderConflictError):
        reserve_remaining_control_budget(repo, "root", "retry-a", plan,
            operation_id="new-op", request_sha256="a" * 64)


@pytest.mark.parametrize("changed_id", ["root", "retry-a"])
def test_stale_admission_observation_cannot_charge_budget(tmp_path, changed_id):
    repo, plan = source(tmp_path)
    records = tuple(repo.get_run_with_order(identifier) for identifier in ("retry-a", "root"))
    before = repo.get_run("root")[FIELD]
    changed = repo.get_run(changed_id)
    changed["error"] = "changed after admission"
    repo.upsert_run(changed)
    with pytest.raises(AuthorityChangedError):
        reserve_remaining_control_budget(repo, "root", "retry-a", plan, operation_id="retry-a",
            request_sha256="a" * 64, authority_observations=records)
    assert repo.get_run("root")[FIELD] == before
