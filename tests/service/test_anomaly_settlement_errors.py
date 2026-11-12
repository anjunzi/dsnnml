"""Error propagation only: injected executor/authority, real SQLite reservation."""

from dataclasses import replace

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import anomaly_preview_budget as budget
from dsnnml.service import anomaly_search_authority as authority
from dsnnml.service import anomaly_search_dispatch as dispatch
from dsnnml.service import node_worker
from dsnnml.service.anomaly_search_admission import execute_supervised_anomaly_recovery
from dsnnml.service.node_runner import NodeExecutionError
from tests.service.test_anomaly_preview_budget import setup
from tests.service.test_anomaly_retry_reservation import child, evidence
from tests.service.test_anomaly_search_execution import context


@pytest.mark.parametrize("canceled", [False, True])
def test_settlement_failure_preserves_original_error_and_fence(tmp_path, monkeypatch, caplog, canceled):
    repo = setup(tmp_path)
    proof = evidence(repo)
    run, _ = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    repo.upsert_run({**run, "status": "running"})
    active = context(tmp_path)
    active = replace(active, runtime=replace(active.runtime, run_id=run["job_id"]))
    monkeypatch.setattr(authority, "reconstruct_anomaly_search_contexts", lambda *a, **k: dict(
        records=[repo.get_run_with_order(run["job_id"]), repo.get_run_with_order("root")], recheck=lambda: None))
    original = (CancellationRequested("original cancellation", "worker") if canceled else
                NodeExecutionError(active, RuntimeError("original checkpoint failure")))
    class Executor:
        def execute(self, *args, **kwargs):
            raise original
    monkeypatch.setattr(node_worker, "NodeProcessExecutor", lambda **kwargs: Executor())
    monkeypatch.setattr(dispatch, "transition_node_start", lambda *a, **k: False)
    secondary = FileNotFoundError("supervisor evidence missing")
    def fail_settlement(*args, **kwargs):
        raise secondary
    monkeypatch.setattr(budget, "settle_recovery_exit", fail_settlement)
    before = repo.get_run("root")
    with pytest.raises(type(original)) as caught:
        execute_supervised_anomaly_recovery(repo, tmp_path, active)
    assert caught.value is original
    assert caught.value.__cause__ is secondary
    assert "supervisor evidence missing" in caplog.text
    assert repo.get_run("root") == before
    assert "anomaly_search_recovery_settlement" not in repo.get_run(run["job_id"])
