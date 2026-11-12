"""Real read-only SQLite child preview plus bounded failure-path tests."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from dsnnml.service import anomaly_search_isolated_preview as isolated
from dsnnml.service.anomaly_preview_budget import (
    EXECUTION_FIELD,
    FIELD,
    budgeted_anomaly_preview,
    settle_recovery_exit,
)
from dsnnml.service.anomaly_search_admission import (
    execute_supervised_anomaly_recovery,
    reserve_anomaly_retry,
)
from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_api import _dataset
from tests.service.test_anomaly_retry_reservation import child
from tests.service.test_anomaly_search_authority import prepared
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_actual_sqlite_and_isolated_numerical_preview(tmp_path):
    _, records = prepared(tmp_path)
    repository = ProductionOrderRepository(tmp_path)
    order = records["root"]["order"]
    repository.reserve(order=order, job_id="root", request_fingerprint="test-only", idempotency_key=None)
    repository.upsert_run(records["root"]["run"])
    path = tmp_path / "not-opened.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(12).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    source = reconstruct_anomaly_search_contexts(repository, tmp_path, "root", source_only=True)["contexts"]["root"]
    request = NodeExecutionRequest(request_id=source.request_id, envelope=source.envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, train_one_epoch_then_fail))
    with pytest.raises(NodeExecutionError, match="trained one epoch"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, observer=StageManifestStore(tmp_path / "root/stages"))
    before = repository.get_run_with_order("root")
    files = {str(p): p.read_bytes() for p in (tmp_path / "root").rglob("*") if p.is_file()}
    result = isolated.isolated_anomaly_preview(repository, tmp_path, "root")
    assert result["preview"]["observations"][0]["action"] == "resume"
    assert result["preview"]["verification_seconds"] > 0
    assert result["preview"]["charged_elapsed_seconds"] + result["preview"]["remaining_seconds"] == pytest.approx(30)
    assert repository.get_run_with_order("root") == before
    assert files == {str(p): p.read_bytes() for p in (tmp_path / "root").rglob("*") if p.is_file()}
    debited = budgeted_anomaly_preview(repository, tmp_path, "root")
    ledger = repository.get_run("root")[FIELD]
    assert ledger["active"] is None and ledger["last"]["outcome"] == "succeeded"
    assert debited["preview"]["budget_persisted"] is True
    assert debited["preview"]["charged_elapsed_seconds"] == ledger["charged_seconds"]
    assert debited["records"][0] == repository.get_run_with_order("root")
    debited["recheck"]()
    assert files == {str(p): p.read_bytes() for p in (tmp_path / "root").rglob("*") if p.is_file()}
    admitted = reserve_anomaly_retry(repository, tmp_path, "root", child())
    assert admitted["replayed"] is False and admitted["dispatch_authorized"] is False
    assert admitted["run"]["status"] == "pending"
    charged = repository.get_run("root")[FIELD]
    repeated = reserve_anomaly_retry(repository, tmp_path, "root", child())
    assert repeated["replayed"] is True and repeated["run"] == admitted["run"]
    assert repository.get_run("root")[FIELD] == charged
    assert not (tmp_path / admitted["run"]["job_id"]).exists()
    running = {**admitted["run"], "status": "running"}
    repository.upsert_run(running)
    workspace = tmp_path / running["job_id"]
    workspace.mkdir()
    (workspace / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (workspace / "status.json").write_text(json.dumps(running), encoding="utf-8")
    active = reconstruct_anomaly_search_contexts(repository, tmp_path, running["job_id"])["contexts"][running["job_id"]]
    with pytest.raises((ValueError, OSError)):
        settle_recovery_exit(repository, tmp_path, running["job_id"], outcome="succeeded")
    assert repository.get_run("root")[EXECUTION_FIELD] is not None
    executed = execute_supervised_anomaly_recovery(repository, tmp_path, active, observer=StageManifestStore(workspace / "stages"))
    assert executed.outputs["summary"]["hpo"]["recovery"]["actions"] == [{"trial": 1, "action": "resume"}]
    assert (workspace / "onnx/blackbox_step.onnx").is_file()
    assert repository.get_run("root")[EXECUTION_FIELD] is None
    assert files == {str(p): p.read_bytes() for p in (tmp_path / "root").rglob("*") if p.is_file()}
    settled = settle_recovery_exit(repository, tmp_path, running["job_id"], outcome="succeeded")
    assert settled["charged_seconds"] > charged["charged_seconds"]
    assert repository.get_run("root")[EXECUTION_FIELD] is None
    assert repository.get_run("root")[FIELD]["charged_seconds"] == settled["charged_seconds"]
    repository.upsert_run(running)
    assert repository.get_run(running["job_id"])["anomaly_search_recovery_settlement"] == settled
    with pytest.raises(ValueError):
        settle_recovery_exit(repository, tmp_path, running["job_id"], outcome="failed")
    with pytest.raises(ValueError, match="exclusively reserved"):
        execute_supervised_anomaly_recovery(repository, tmp_path, active)


@pytest.mark.parametrize("failure", ["timeout", "exit"])
def test_failed_child_releases_slot_and_timeout_is_bounded(tmp_path, monkeypatch, failure):
    from dsnnml.service import anomaly_search_authority as authority
    observation = dict(records=[], sources={"root": {"charged_elapsed_seconds": 1}},
        contexts={"root": SimpleNamespace(parameters={"hpo": {"timeout_seconds": 30}})}, recheck=lambda: None)
    monkeypatch.setattr(authority, "inspect_anomaly_stopped_sources", lambda *a, **k: observation)
    def run(*args, **kwargs):
        assert 0 < kwargs["timeout"] <= 29
        return dict(timed_out=failure == "timeout", tree={"exitcode": 1})
    monkeypatch.setattr(isolated, "run_owned_preview", run)
    for _ in range(2):
        with pytest.raises(TimeoutError if failure == "timeout" else ValueError, match="timed out|failed"):
            isolated.isolated_anomaly_preview(None, tmp_path, "root")


def test_busy_preview_rejects_without_spawn(tmp_path):
    assert isolated._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(ValueError, match="busy"):
            isolated.isolated_anomaly_preview(None, tmp_path, "root")
    finally:
        isolated._SLOT.release()


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_real_preview_exit_before_settlement_recovers_on_restart(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_preview_budget as budget
    from dsnnml.service.job_manager import JobManager

    _, records = prepared(tmp_path)
    repository = ProductionOrderRepository(tmp_path)
    repository.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test-only", idempotency_key=None)
    repository.upsert_run(records["root"]["run"])
    path = tmp_path / "not-opened.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(12).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    source = reconstruct_anomaly_search_contexts(repository, tmp_path, "root", source_only=True)["contexts"]["root"]
    request = NodeExecutionRequest(request_id=source.request_id, envelope=source.envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, train_one_epoch_then_fail))
    with pytest.raises(NodeExecutionError, match="trained one epoch"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, observer=StageManifestStore(tmp_path / "root/stages"))
    def interrupt(*args, **kwargs):
        raise SystemExit("after receipt before settlement")
    monkeypatch.setattr(budget, "settle_preview_budget", interrupt)
    with pytest.raises(SystemExit, match="after receipt"):
        budgeted_anomaly_preview(repository, tmp_path, "root")
    before = repository.get_run("root")
    assert before[FIELD]["active"] is not None
    assert len(list((tmp_path / "preview-exits/root").glob("*.json"))) == 1
    manager = JobManager(tmp_path)
    try:
        after = repository.get_run("root")
        assert after["status"] == "failed" and after[FIELD]["active"] is None
        assert after[FIELD]["charged_seconds"] > before[FIELD]["charged_seconds"]
        assert after[FIELD]["last"]["settlement_reason"] == "restart_stopped_preview"
        manager._recover_orphans()
        assert repository.get_run("root") == after and not manager._futures
    finally:
        manager.shutdown()
