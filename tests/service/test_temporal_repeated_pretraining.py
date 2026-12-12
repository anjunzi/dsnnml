"""Repeated real upstream failures must retain every stopped unstarted ancestor."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import node_context, started_retry
from tests.service.test_temporal_pretraining_registration import proposed


def failed_projection_publication(context):
    import os
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    original = os.replace

    def replace(source, destination):
        if Path(destination).name == "projection.pt":
            raise OSError("synthetic repeated POD publish failure")
        return original(source, destination)

    with patch("os.replace", side_effect=replace):
        return execute_temporal_node(context)


def repeated_failure(tmp_path):
    order, jobs, repository, registered, token = started_retry(tmp_path)
    root = jobs / "pending-child"
    context = node_context(order, jobs, registered, token)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("PODReducer", failed_projection_publication))
    request = NodeExecutionRequest(request_id=f"pending-child:{context.stage_id}:{context.node_id}",
        envelope=context.envelope, runtime=context.runtime)
    source_before = snapshot(jobs / "source")
    try:
        with pytest.raises(NodeExecutionError):
            NodeProcessExecutor(timeout_seconds=30).execute(registry, request,
                observer=StageManifestStore(root / "stages"))
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})
    assert snapshot(jobs / "source") == source_before
    assert not list(root.rglob("*-resume.json"))
    stage = json.loads(next((root / "stages").glob("*.json")).read_text("utf-8"))
    assert stage["status"] == "failed" and "synthetic repeated POD publish failure" in stage["error"]
    return order, jobs, repository


@pytest.fixture(scope="module")
def repeated_source(tmp_path_factory):
    return repeated_failure(tmp_path_factory.mktemp("two-failed-pods"))


def test_two_real_pod_failures_keep_full_unstarted_recovery_lineage(repeated_source):
    order, jobs, repository = repeated_source
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    assert [record["run"]["job_id"] for record in guard["records"]] == ["pending-child", "source"]
    guard["recheck"]()
    assert "temporal_retry_fields" not in guard  # There has still been no training.
    assert all(snapshot(jobs / name) == files for name, files in before.items())


def reserve_next(source, run_id, *, evidence=None, records=None):
    order, _, repository = source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = proposed(order)
    body = json.dumps({"source_job_id": "pending-child", "reason": "synthetic"},
                      sort_keys=True, separators=(",", ":"))
    proposal.update(job_id=run_id, source_job_id="pending-child", attempt=3,
                    retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest())
    records = guard["records"] if records is None else records
    return repository.reserve_retry(source=records[0], initial_run=proposal,
        authority_observations=tuple(records[1:]),
        ordinary_recovery=guard["ordinary_recovery"] if evidence is None else evidence)[0]


def test_third_run_delivers_first_training_with_both_failed_ancestors(repeated_source):
    import torch

    order, jobs, repository = repeated_source
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    run_id = "third-first-training"
    registered = reserve_next(repeated_source, run_id)
    assert registered[PRETRAINING_FIELD]["source_job_id"] == "pending-child"
    assert "s3_temporal_checkpoint_claim" not in registered
    authority.require_dispatch(repository, run_id)
    root = jobs / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [("pending-child", jobs / "pending-child/stages")],
            "run_resume_sources": [("pending-child", jobs / "pending-child")]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        training = json.loads(context.card_path.read_text("utf-8"))["training"]
        assert training["pretraining_source_job_id"] == "pending-child"
        assert training["resumed_from_epoch"] == 0
        payload = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                             map_location="cpu", weights_only=True)
        assert payload["completed_epoch"] == 2
        assert payload["s3_temporal_checkpoint"]["source_pretraining"] == registered[PRETRAINING_FIELD]
        assert "source_checkpoint" not in payload["s3_temporal_checkpoint"]
        assert context.model_path.is_file()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})


@pytest.mark.parametrize("ancestor", ["source", "pending-child"])
@pytest.mark.parametrize("fault", ["manifest", "checkpoint", "lstm_artifact"])
def test_repeated_failure_queue_rechecks_every_unstarted_ancestor(repeated_source, ancestor, fault):
    order, jobs, repository = repeated_source
    run_id = "queued-" + ancestor + "-" + fault
    registered = reserve_next(repeated_source, run_id)
    guard = authority.prepare_recovery(repository, "pending-child", order)
    root = jobs / ancestor
    pointer = (next((root / "stages").glob("*.json")) if fault == "manifest" else
               root / "checkpoints/in_progress/unexplained.pt" if fault == "checkpoint" else
               root / "temporal" / hashlib.sha256(b"network").hexdigest()[:24] / "unexplained.pt")
    saved = pointer.read_bytes() if pointer.exists() else None
    try:
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_bytes(saved + b" " if saved is not None else b"synthetic unexplained progress")
        before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
        with pytest.raises(RecoveryStopUnverifiedError):
            guard["recheck"]()
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, run_id)
        assert repository.get_run(run_id) == registered and not (jobs / run_id).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if saved is None:
            pointer.unlink(missing_ok=True)  # Only this test's injected synthetic fault file.
        else:
            pointer.write_bytes(saved)


@pytest.mark.parametrize("fault", ["missing_root", "reordered", "root_claim", "parent_digest", "parent_id"])
def test_repeated_failure_registration_requires_complete_bound_phase_chain(repeated_source, fault):
    order, jobs, repository = repeated_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    records = deepcopy(guard["records"])
    if fault == "missing_root":
        records.pop()
    elif fault == "reordered":
        records.reverse()
    elif fault == "root_claim":
        records[-1]["run"][PRETRAINING_FIELD] = deepcopy(records[0]["run"][PRETRAINING_FIELD])
    else:
        records[0]["run"][PRETRAINING_FIELD]["manifest_sha256" if fault == "parent_digest" else "source_job_id"] = (
            "0" * 64 if fault == "parent_digest" else "unrelated")
    run_id = "invalid-phase-" + fault
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    with pytest.raises(ValueError):
        reserve_next(repeated_source, run_id, records=records, evidence=guard["ordinary_recovery"])
    assert repository.get_run(run_id) is None and not (jobs / run_id).exists()
    assert all(snapshot(jobs / name) == files for name, files in before.items())
