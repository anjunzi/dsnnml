"""Real owned abnormal/timeout probes, synthetic preview; no model training."""

import json
import os
import time

import pytest

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_retry_reservation import evidence
from tests.service.test_anomaly_search_authority import prepared


def crash_probe(context):
    (context.runtime.local_workspace() / "probe-started").write_text("crash", encoding="utf-8")
    os._exit(7)


def timeout_probe(context):
    (context.runtime.local_workspace() / "probe-started").write_text("timeout", encoding="utf-8")
    time.sleep(20)


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence")
@pytest.mark.parametrize("mode", ["crash", "timeout"])
def test_stopped_failure_settles_but_cannot_authorize_recovery(tmp_path, monkeypatch, mode):
    from dsnnml.service import anomaly_search_admission as admission
    from dsnnml.service import anomaly_search_lifecycle as lifecycle
    from dsnnml.service import node_worker
    from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
    from dsnnml.service.anomaly_search_supervision import (
        inspect_anomaly_failure,
        inspect_anomaly_stopped_failure,
    )
    from dsnnml.service.node_runner import NodeExecutionRequest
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
        monkeypatch.setattr(admission, "_reserved_worker", crash_probe if mode == "crash" else timeout_probe)
        executor_type = node_worker.NodeProcessExecutor
        def bounded_executor(**kwargs):
            kwargs["timeout_seconds"] = 7
            return executor_type(**kwargs)
        monkeypatch.setattr(node_worker, "NodeProcessExecutor", bounded_executor)
        run, _ = manager._retry_anomaly_search("root", idempotency_key="stopped-" + mode)
        identifier = run["job_id"]
        with manager._lock:
            future = manager._futures[identifier]
        future.result(timeout=20)
        final = repo.get_run(identifier)
        assert final["status"] == "failed", final
        assert final["anomaly_search_recovery_settlement"]["outcome"] == "failed"
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert repo.get_run("root")[FIELD]["charged_seconds"] > proof["budget"]["charged_seconds"]
        assert (tmp_path / identifier / "probe-started").is_file()
        assert ("exitcode=7" if mode == "crash" else "exceeded 7 seconds") in final["error"]
        observed = reconstruct_anomaly_search_contexts(repo, tmp_path, identifier, source_only=True)
        active = observed["contexts"][identifier]
        request = NodeExecutionRequest(request_id=active.request_id, envelope=active.envelope, runtime=active.runtime)
        receipt = inspect_anomaly_stopped_failure(request)
        assert receipt["tree_observation"]["active_processes"] == 0
        assert receipt["recovery_authorized"] is False
        with pytest.raises((OSError, ValueError)):
            inspect_anomaly_failure(request)
        path = tmp_path / identifier / "supervised-anomaly-stopped.json"
        original = path.read_bytes()
        try:
            value = json.loads(original)
            value["tree_observation"]["active_processes"] = 1
            path.write_text(json.dumps(value), encoding="utf-8")
            with pytest.raises(ValueError):
                inspect_anomaly_stopped_failure(request)
        finally:
            path.write_bytes(original)
    finally:
        manager.shutdown()
