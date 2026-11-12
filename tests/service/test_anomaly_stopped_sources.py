"""Real stopped worker/stage evidence with an injected Run repository."""

import json
import os

import numpy as np
import pytest

from dsnnml.service.anomaly_search_authority import (
    inspect_anomaly_stopped_sources,
    preview_authoritative_anomaly_recovery,
    reconstruct_anomaly_search_contexts,
)
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_api import _dataset
from tests.service.test_anomaly_search_authority import prepared
from tests.service.test_anomaly_search_supervision import failed_search


def train_one_epoch_then_fail(context):
    from dsnnml.service.anomaly_search_execution import execute_anomaly_search
    from dsnnml.training.resume_checkpoint import RunCheckpointStore
    save = RunCheckpointStore.save
    def stop(self, *args, **kwargs):
        save(self, *args, **kwargs)
        raise RuntimeError("trained one epoch then failed")
    RunCheckpointStore.save = stop
    try:
        execute_anomaly_search(context)
    finally:
        RunCheckpointStore.save = save


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_authority_stage_and_supervised_exit_must_agree(tmp_path):
    repo, records = prepared(tmp_path)
    source = reconstruct_anomaly_search_contexts(repo, tmp_path, "root", source_only=True)["contexts"]["root"]
    request = NodeExecutionRequest(request_id=source.request_id, envelope=source.envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, failed_search))
    observer = StageManifestStore(tmp_path / "root/stages")
    with pytest.raises(NodeExecutionError, match="synthetic Transformer"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(registry, request, observer=observer)
    authority = inspect_anomaly_stopped_sources(repo, tmp_path, "child")
    evidence = authority["sources"]["root"]
    assert evidence["charged_elapsed_seconds"] == evidence["receipt"]["elapsed_seconds_upper_bound"]
    assert evidence["charged_elapsed_seconds"] > 0
    assert authority["resume_authorized"] is False
    inspect_anomaly_stopped_sources(repo, tmp_path, "root", source_only=True)
    stage_path = next((tmp_path / "root/stages").glob("*.json"))
    before = stage_path.read_bytes()
    stage = json.loads(before)
    stage["execution_request_id"] = "unrelated-request"
    stage_path.write_text(json.dumps(stage), encoding="utf-8")
    with pytest.raises(ValueError, match="failed stage differs"):
        authority["recheck"]()
    stage_path.write_bytes(before)
    authority["recheck"]()
    records["root"]["run"]["status"] = "running"
    (tmp_path / "root/status.json").write_text(json.dumps(records["root"]["run"]), encoding="utf-8")
    with pytest.raises(ValueError):
        authority["recheck"]()


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_numerical_preview_uses_supervisor_budget_not_caller_time(tmp_path):
    repo, _ = prepared(tmp_path)
    data_path = tmp_path / "not-opened.npz"
    arrays = _dataset(data_path)
    arrays["validation_windows"] = np.random.default_rng(321).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(data_path, **arrays)
    source = reconstruct_anomaly_search_contexts(repo, tmp_path, "root", source_only=True)["contexts"]["root"]
    request = NodeExecutionRequest(request_id=source.request_id, envelope=source.envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, train_one_epoch_then_fail))
    with pytest.raises(NodeExecutionError, match="trained one epoch"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, observer=StageManifestStore(tmp_path / "root/stages"))
    evidence = preview_authoritative_anomaly_recovery(repo, tmp_path, "root")
    preview = evidence["preview"]
    assert preview["observations"][0]["action"] == "resume"
    assert preview["observations"][0]["completed_epoch"] == 1
    assert preview["charged_elapsed_seconds"] > evidence["sources"]["root"]["charged_elapsed_seconds"]
    assert preview["recovery_authorized"] is False
