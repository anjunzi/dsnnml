"""Interrupt around settlement after an actual owned exit; no training."""

import json
import os
import time

import pytest

from dsnnml.service import anomaly_preview_budget as budget
from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service import anomaly_search_lifecycle as lifecycle
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_retry_reservation import evidence
from tests.service.test_anomaly_search_authority import prepared
from tests.service.test_anomaly_search_cancellation import await_cancellation, ignore_cancellation
from tests.service.test_anomaly_stopped_settlement import crash_probe


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence")
@pytest.mark.parametrize("receipt", ["valid", "missing", "tampered", "settled_missing"])
@pytest.mark.parametrize("mode", ["crash", "cancel", "forced"])
def test_restart_settles_only_verified_failed_exit(tmp_path, monkeypatch, receipt, mode):
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    repo = manager._orders
    repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="restart", idempotency_key=None)
    repo.upsert_run(records["root"]["run"])
    proof = evidence(repo)
    original_settle = budget.settle_recovery_exit

    def reserve(repository, jobs_root, source_id, initial):
        run, replayed = repository.reserve_retry(source=repository.get_run_with_order(source_id),
            initial_run=initial, anomaly_recovery=proof)
        return {"run": run, "replayed": replayed}

    def interrupt(*args, **kwargs):
        # Simulate loss of control flow without killing the test host. The
        # supervisor has already joined the real worker and sealed its exit.
        if receipt == "settled_missing":
            original_settle(*args, **kwargs)
        raise SystemExit("test interruption around settlement")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(lifecycle, "reserve_anomaly_retry", reserve)
            patch.setattr(admission, "_reserved_worker", {
                "crash": crash_probe, "cancel": await_cancellation, "forced": ignore_cancellation}[mode])
            if mode == "forced":
                from dsnnml.service import node_worker
                executor_type = node_worker.NodeProcessExecutor
                def bounded_executor(**kwargs):
                    return executor_type(cancel_grace_seconds=.1, **kwargs)
                patch.setattr(node_worker, "NodeProcessExecutor", bounded_executor)
            patch.setattr(budget, "settle_recovery_exit", interrupt)
            run, _ = manager._retry_anomaly_search("root", idempotency_key="restart-stopped")
            identifier = run["job_id"]
            with manager._lock:
                future = manager._futures.get(identifier)
            assert future is not None
            if mode != "crash":
                marker = tmp_path / identifier / "worker-ready"
                deadline = time.monotonic() + 15
                while not marker.exists() and not future.done() and time.monotonic() < deadline:
                    time.sleep(.02)
                assert marker.exists()
                manager.cancel(identifier, reason="restart cancellation test")
            with pytest.raises(SystemExit, match="around settlement"):
                future.result(timeout=30)
    finally:
        manager.shutdown()
    assert repo.get_run(identifier)["status"] == ("running" if mode == "crash" else "canceling")
    committed_root = repo.get_run("root")
    committed_run = repo.get_run(identifier)
    assert (committed_root[budget.EXECUTION_FIELD] is None) == (receipt == "settled_missing")
    path = tmp_path / identifier / ("supervised-anomaly-stopped.json" if mode == "crash" else "supervised-anomaly-cancel.json")
    assert path.is_file()
    if receipt in {"missing", "settled_missing"}:
        path.unlink()  # Only this test's disposable receipt.
    elif receipt == "tampered":
        value = json.loads(path.read_text(encoding="utf-8"))
        value["tree_observation"]["active_processes"] = 1
        path.write_text(json.dumps(value), encoding="utf-8")
    restarted = JobManager(tmp_path)
    try:
        final = repo.get_run(identifier)
        root = repo.get_run("root")
        outcome = "canceled" if mode != "crash" and receipt in {"valid", "settled_missing"} else "failed"
        assert final["status"] == outcome
        if receipt in {"valid", "settled_missing"}:
            assert final["anomaly_search_recovery_settlement"]["outcome"] == outcome
            if outcome == "canceled":
                assert final["cancel_reason"] == "restart cancellation test"
                assert final["cancel_safe_point"] == "service_restart_verified_exit"
                assert final["error"] is None
            assert root[budget.EXECUTION_FIELD] is None
            assert root[budget.FIELD]["charged_seconds"] > proof["budget"]["charged_seconds"]
            if receipt == "settled_missing":
                assert root == committed_root
                assert final["anomaly_search_recovery_settlement"] == committed_run["anomaly_search_recovery_settlement"]
        else:
            assert "anomaly_search_recovery_settlement" not in final
            assert root[budget.EXECUTION_FIELD] is not None
            assert root[budget.FIELD] == proof["budget"]
        restarted._recover_orphans()
        assert repo.get_run("root") == root
        assert repo.get_run(identifier) == final
        assert restarted._futures == {}
    finally:
        restarted.shutdown()
