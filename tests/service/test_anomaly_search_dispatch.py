"""Real SQLite start/abandon races; no model training or external process."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.anomaly_search_dispatch import (
    DISPATCH_FIELD,
    transition_dispatch,
    transition_node_start,
)
from tests.service.test_anomaly_preview_budget import setup
from tests.service.test_anomaly_retry_reservation import child, evidence


def reserved(tmp_path):
    repo = setup(tmp_path)
    proof = evidence(repo)
    run, _ = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    return repo, run


def test_unstarted_release_fences_late_worker_and_keeps_paid_preview(tmp_path):
    repo, run = reserved(tmp_path)
    budget = repo.get_run("root")[FIELD]
    assert transition_dispatch(repo, run["job_id"], start=False, reason="queue_rejected")
    assert not transition_dispatch(repo, run["job_id"], start=True)
    assert repo.get_run("root")[EXECUTION_FIELD] is None
    assert repo.get_run("root")[FIELD] == budget
    repo.upsert_run(run)  # stale ordinary status writer cannot reset the gate
    assert repo.get_run(run["job_id"])[DISPATCH_FIELD]["state"] == "closed_without_start"


def test_started_run_cannot_use_unstarted_release(tmp_path):
    repo, run = reserved(tmp_path)
    assert transition_dispatch(repo, run["job_id"], start=True)
    assert not transition_dispatch(repo, run["job_id"], start=False, reason="queue_rejected")
    assert not transition_dispatch(repo, run["job_id"], start=True)
    assert repo.get_run("root")[EXECUTION_FIELD] == run["anomaly_search_recovery"]


def test_start_and_abandon_have_exactly_one_winner(tmp_path):
    repo, run = reserved(tmp_path)
    barrier = Barrier(2)
    def race(start):
        barrier.wait(timeout=5)
        return transition_dispatch(repo, run["job_id"], start=start, reason="queue_rejected")
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(race, [True, False]))
    assert sum(outcomes) == 1
    state = repo.get_run(run["job_id"])[DISPATCH_FIELD]["state"]
    assert (repo.get_run("root")[EXECUTION_FIELD] is None) == (state == "closed_without_start")


def test_node_permission_and_prelaunch_close_have_exactly_one_winner(tmp_path):
    repo, run = reserved(tmp_path)
    assert transition_dispatch(repo, run["job_id"], start=True)
    run["status"] = "running"
    repo.upsert_run(run)
    budget = repo.get_run("root")[FIELD]
    barrier = Barrier(2)
    def race(start):
        barrier.wait(timeout=5)
        return transition_node_start(repo, run["job_id"], start=start)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(race, [True, False]))
    assert sum(outcomes) == 1
    state = repo.get_run(run["job_id"])[DISPATCH_FIELD]["state"]
    assert state in {"node_started", "closed_before_node"}
    assert (repo.get_run("root")[EXECUTION_FIELD] is None) == (state == "closed_before_node")
    assert repo.get_run("root")[FIELD] == budget
    assert not transition_node_start(repo, run["job_id"], start=True)
    assert not transition_node_start(repo, run["job_id"], start=False)
    repo.upsert_run(run)
    assert repo.get_run(run["job_id"])[DISPATCH_FIELD]["state"] == state
