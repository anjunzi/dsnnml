"""Actual manager preparation failure, synthetic source preview; no training."""

import pytest

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.job_manager import JobManager
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_retry_reservation import evidence
from tests.service.test_anomaly_search_authority import prepared


@pytest.mark.parametrize("failure", ["observer", "executor", "started", "cleanup_error"])
def test_observer_failure_before_process_permission_closes_gate(tmp_path, monkeypatch, failure):
    from dsnnml.service import anomaly_search_lifecycle as lifecycle
    from dsnnml.service.anomaly_search_dispatch import transition_node_start
    # Only preparation/SQLite cleanup is under test; no worker can launch.
    monkeypatch.setattr(lifecycle, "require_runtime", lambda *a: None)
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        proof = evidence(repo)
        def reserve(repository, jobs_root, source_id, initial):
            run, replayed = repository.reserve_retry(source=repository.get_run_with_order(source_id),
                initial_run=initial, anomaly_recovery=proof)
            return {"run": run, "replayed": replayed}
        monkeypatch.setattr(lifecycle, "reserve_anomaly_retry", reserve)
        def unavailable_manifest(self, context):
            if failure == "started":
                assert transition_node_start(repo, context.runtime.run_id, start=True)
            raise OSError("injected stage manifest unavailable before process launch")
        if failure in {"observer", "started"}:
            monkeypatch.setattr(StageManifestStore, "restore", unavailable_manifest)
        else:
            from dsnnml.service.node_worker import NodeProcessExecutor
            def unavailable_executor(self, *args, **kwargs):
                raise OSError("injected stage manifest unavailable during executor construction")
            monkeypatch.setattr(NodeProcessExecutor, "__init__", unavailable_executor)
        if failure == "cleanup_error":
            from dsnnml.service import anomaly_search_dispatch as dispatch
            def unavailable_cleanup(*args, **kwargs):
                raise OSError("injected cleanup storage failure")
            monkeypatch.setattr(dispatch, "transition_node_start", unavailable_cleanup)
        run, _ = manager._retry_anomaly_search("root", idempotency_key="prelaunch-failure")
        identifier = run["job_id"]
        with manager._lock:
            future = manager._futures.get(identifier)
        if future is not None:
            future.result(timeout=10)
        final = repo.get_run(identifier)
        assert final["status"] == "failed"
        assert "stage manifest unavailable" in final["error"]
        if failure in {"started", "cleanup_error"}:
            assert final["anomaly_search_dispatch"]["state"] == ("node_started" if failure == "started" else "started")
            assert repo.get_run("root")[EXECUTION_FIELD] == final["anomaly_search_recovery"]
        else:
            assert final["anomaly_search_dispatch"]["state"] == "closed_before_node"
            assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert repo.get_run("root")[FIELD] == proof["budget"]
        assert "anomaly_search_recovery_settlement" not in final
        assert not (tmp_path / identifier / "supervised-anomaly-stopped.json").exists()
        assert not (tmp_path / identifier / "anomaly-search").exists()
        if failure != "cleanup_error":
            assert not transition_node_start(repo, identifier, start=True)
    finally:
        manager.shutdown()
