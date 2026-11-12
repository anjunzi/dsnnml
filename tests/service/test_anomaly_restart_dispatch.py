"""Real restart/gate transactions, synthetic evidence; no worker or training."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.anomaly_search_dispatch import (
    DISPATCH_FIELD,
    reconcile_unstarted,
    transition_dispatch,
    transition_node_start,
)
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_search_dispatch import reserved


@pytest.mark.parametrize("state", ["pending", "started", "canceling", "node_started"])
def test_restart_closes_only_unused_permission(tmp_path, state):
    repo, run = reserved(tmp_path)
    identifier = run["job_id"]
    if state != "pending":
        assert transition_dispatch(repo, identifier, start=True)
        run["status"] = "running"
        repo.upsert_run(run)
        if state == "node_started":
            assert transition_node_start(repo, identifier, start=True)
        elif state == "canceling":
            run["status"] = "canceling"
            repo.upsert_run(run)
    budget = repo.get_run("root")[FIELD]
    manager = JobManager(tmp_path)
    try:
        final = repo.get_run(identifier)
        assert final["status"] == "failed"
        assert final[DISPATCH_FIELD]["state"] == ("node_started" if state == "node_started" else "closed_before_node")
        assert (repo.get_run("root")[EXECUTION_FIELD] is None) == (state != "node_started")
        assert repo.get_run("root")[FIELD] == budget
        assert not transition_dispatch(repo, identifier, start=True)
        assert not transition_node_start(repo, identifier, start=True)
        assert manager._futures == {}
        assert "anomaly_search_recovery_settlement" not in final
    finally:
        manager.shutdown()


@pytest.mark.parametrize("change", ["snapshot", "owner", "budget"])
def test_changed_evidence_cannot_release_root(tmp_path, change):
    repo, run = reserved(tmp_path)
    observed = repo.get_run(run["job_id"])
    if change == "snapshot":
        run["error"] = "changed"
        repo.upsert_run(run)
    else:
        with repo._connect() as connection:
            root = repo._run_with_order(connection, "root")["run"]
            if change == "owner":
                root[EXECUTION_FIELD] = {"different": True}
            else:
                root[FIELD] = {"different": True}
            repo._upsert_run(connection, root)
    before = repo.list_runs()
    assert reconcile_unstarted(repo, observed, finished_at="test") is None
    assert repo.list_runs() == before


def test_restart_and_late_node_start_have_one_winner(tmp_path):
    repo, run = reserved(tmp_path)
    identifier = run["job_id"]
    assert transition_dispatch(repo, identifier, start=True)
    run["status"] = "running"
    repo.upsert_run(run)
    observed = repo.get_run(identifier)
    barrier = Barrier(2)

    def race(start):
        barrier.wait(timeout=5)
        if start:
            return transition_node_start(repo, identifier, start=True)
        return reconcile_unstarted(repo, observed, finished_at="test") is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(race, [True, False]))
    assert sum(outcomes) == 1
    final = repo.get_run(identifier)
    assert (final[DISPATCH_FIELD]["state"] == "node_started") == outcomes[0]
    assert (repo.get_run("root")[EXECUTION_FIELD] is None) == outcomes[1]
    assert final["status"] == ("running" if outcomes[0] else "failed")
