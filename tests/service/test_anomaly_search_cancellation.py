"""Actual cooperative worker cancellation; source preview is a transaction fixture."""

import json
import os
import time

import pytest

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_retry_reservation import evidence
from tests.service.test_anomaly_search_authority import prepared


def await_cancellation(context):
    marker = context.runtime.local_workspace() / "worker-ready"
    marker.write_text("ready", encoding="utf-8")
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        context.cancellation_token.raise_if_requested("test_cooperative_worker")
        time.sleep(.01)
    raise AssertionError("cancellation was not delivered")


def ignore_cancellation(context):
    (context.runtime.local_workspace() / "worker-ready").write_text("ready", encoding="utf-8")
    time.sleep(20)
    raise AssertionError("worker was not terminated")


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
@pytest.mark.parametrize("forced", [False, True])
def test_running_cancel_is_sealed_and_settled_only_after_worker_exit(tmp_path, monkeypatch, forced):
    from dsnnml.service import anomaly_search_admission as admission
    from dsnnml.service import anomaly_search_lifecycle as lifecycle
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
        monkeypatch.setattr(admission, "_reserved_worker", ignore_cancellation if forced else await_cancellation)
        if forced:
            from dsnnml.service import node_worker
            executor_type = node_worker.NodeProcessExecutor
            def bounded_executor(**kwargs):
                return executor_type(cancel_grace_seconds=.1, **kwargs)
            monkeypatch.setattr(node_worker, "NodeProcessExecutor", bounded_executor)
        run, _ = manager._retry_anomaly_search("root", idempotency_key="running-cancel")
        with manager._lock:
            future = manager._futures[run["job_id"]]
        deadline = time.monotonic() + 15
        marker = tmp_path / run["job_id"] / "worker-ready"
        while not marker.exists() and not future.done() and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists(), repo.get_run(run["job_id"])
        assert repo.get_run("root")[EXECUTION_FIELD] is not None
        from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
        from dsnnml.service.anomaly_search_supervision import inspect_anomaly_cancellation
        from dsnnml.service.node_runner import NodeExecutionRequest
        authority = reconstruct_anomaly_search_contexts(repo, tmp_path, run["job_id"])
        context = authority["contexts"][run["job_id"]]
        request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope,
                                       runtime=context.runtime)
        manager.cancel(run["job_id"], reason="test running cancellation")
        future.result(timeout=20)
        final = repo.get_run(run["job_id"])
        assert final["status"] == "canceled", final
        assert final["anomaly_search_recovery_settlement"]["outcome"] == "canceled"
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert (tmp_path / run["job_id"] / "supervised-anomaly-cancel.json").is_file()
        assert not (tmp_path / run["job_id"] / "anomaly-search").exists()
        receipt = inspect_anomaly_cancellation(request)
        assert receipt["recovery_authorized"] is False
        assert receipt["kind"] == ("transformer_forced_cancellation_exit" if forced
                                    else "transformer_reported_cancellation_exit")
        assert (receipt["tree_observation"]["exitcode"] != 0) is forced
        assert receipt["elapsed_seconds_upper_bound"] > 0
        path = tmp_path / run["job_id"] / "supervised-anomaly-cancel.json"
        original = path.read_bytes()
        changes = [("request_sha256", "0" * 64), ("recovery_authorized", True),
                   ("elapsed_seconds_upper_bound", -1), ("elapsed_seconds_upper_bound", True),
                   ("elapsed_seconds_upper_bound", float("inf")),
                   ("elapsed_seconds_upper_bound", 10 ** 1000)]
        try:
            for key, value in changes:
                modified = json.loads(original)
                modified[key] = value
                path.write_text(json.dumps(modified), encoding="utf-8")
                with pytest.raises(ValueError):
                    inspect_anomaly_cancellation(request)
            modified = json.loads(original)
            modified["tree_observation"]["active_processes"] = 1
            path.write_text(json.dumps(modified), encoding="utf-8")
            with pytest.raises(ValueError, match="tree observation"):
                inspect_anomaly_cancellation(request)
        finally:
            path.write_bytes(original)
        assert inspect_anomaly_cancellation(request) == receipt
    finally:
        manager.shutdown()
