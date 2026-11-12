"""Actual supervised failed retry -> next retry; at most two fitted epochs."""

import hashlib
import json
import os

import numpy as np
import pytest

from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_api import _dataset
from tests.service.test_anomaly_search_authority import prepared
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


def fail_publish_worker(context):
    from dsnnml.service import anomaly_search_execution as execution
    original = execution._publish
    def fail(*args, **kwargs):
        raise RuntimeError("injected search publication failure")
    execution._publish = fail
    try:
        return admission._reserved_worker(context)
    finally:
        execution._publish = original


def no_training_worker(context):
    import torch
    original = torch.optim.Adam.step
    def forbidden(*args, **kwargs):
        raise AssertionError("completed candidate must not train again")
    torch.optim.Adam.step = forbidden
    try:
        return admission._reserved_worker(context)
    finally:
        torch.optim.Adam.step = original


def initial_child(source, attempt):
    key = "chain"
    return dict(job_id="retry-" + hashlib.sha256((source + "\0" + key).encode()).hexdigest()[:20],
        order_id="order", status="pending", source_job_id=source, root_job_id="root", attempt=attempt,
        device="cpu", delivery_options={}, retry_reason="test", retry_idempotency_key=key,
        retry_request_fingerprint=_fingerprint({"source_job_id": source, "reason": "test"}))


def run_default_retry(repo, workspace, order, source):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.runner import DefaultJobRunner, JobContext
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    ctx = JobContext(job_id=workspace.name, device="cpu", job_dir=workspace,
        events_path=workspace / "events.jsonl", card_path=workspace / "card.json",
        extra={"execution_profile": profile, "artifact_bindings": ArtifactBindingSet.from_raw(graph, order["data_bindings"]),
               "config_digest": execution_config_digest(profile, order), "production_order": order,
               "stage_manifests": StageManifestStore(workspace / "stages"), "order_repository": repo,
               "defer_anomaly_checkpoint_cleanup": True, "run_resume_sources": [(source, workspace.parent / source)]})
    return DefaultJobRunner()._run_stateless_onnx_node(ctx, "TransformerAnomalyDetector")


def test_default_runner_cannot_recover_without_service_repository(tmp_path):
    _, records = prepared(tmp_path)
    with pytest.raises(ValueError, match="service repository"):
        run_default_retry(None, tmp_path / "child", records["root"]["order"], "root")
    assert not (tmp_path / "child/anomaly-search").exists()


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_reported_failed_retry_can_recover_without_retraining(tmp_path, monkeypatch):
    _, records = prepared(tmp_path)
    order = records["root"]["order"]
    # More wall-clock allowance for three spawned workers, not more epochs.
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 60
    order["data_bindings"]["detector.training_data"]["metadata"]["contract_id"] = "window-anomaly-search-v1"
    (tmp_path / "root/order.json").write_text(json.dumps(order), encoding="utf-8")
    repo = ProductionOrderRepository(tmp_path)
    repo.reserve(order=order, job_id="root", request_fingerprint="chain-test", idempotency_key=None)
    repo.upsert_run(records["root"]["run"])
    path = tmp_path / "not-opened.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(12).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    context = reconstruct_anomaly_search_contexts(repo, tmp_path, "root", source_only=True)["contexts"]["root"]
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(context.component, train_one_epoch_then_fail))
    request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
    with pytest.raises(NodeExecutionError, match="trained one epoch"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, observer=StageManifestStore(tmp_path / "root/stages"))
    source = "root"
    charges = []
    for attempt in (2, 3):
        run = admission.reserve_anomaly_retry(repo, tmp_path, source, initial_child(source, attempt))["run"]
        run["status"] = "running"
        repo.upsert_run(run)
        workspace = tmp_path / run["job_id"]
        workspace.mkdir()
        (workspace / "order.json").write_text(json.dumps(order), encoding="utf-8")
        (workspace / "status.json").write_text(json.dumps(run), encoding="utf-8")
        context = reconstruct_anomaly_search_contexts(repo, tmp_path, run["job_id"])["contexts"][run["job_id"]]
        monkeypatch.setattr(admission, "_reserved_worker", fail_publish_worker if attempt == 2 else no_training_worker)
        if attempt == 2:
            with pytest.raises(NodeExecutionError, match="publication failure"):
                run_default_retry(repo, workspace, order, source)
            failed = {**repo.get_run(run["job_id"]), "status": "failed"}
            repo.upsert_run(failed)
            (workspace / "status.json").write_text(json.dumps(failed), encoding="utf-8")
        else:
            result = run_default_retry(repo, workspace, order, source)
            assert result["hpo"]["recovery"]["actions"] == [{"trial": 1, "action": "verify_completed"}]
            assert (workspace / "onnx/blackbox_step.onnx").is_file()
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        charges.append(repo.get_run("root")[FIELD]["charged_seconds"])
        source = run["job_id"]
    assert 0 < charges[0] < charges[1] < 60
