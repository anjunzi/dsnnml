"""Actual first training after a proven upstream failure, with source retention."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.s3_temporal_recovery import context_for
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint_isolated
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_observation import failed_upstream
from tests.service.test_temporal_pretraining_registration import FIELD, proposed


def change_source_after_checkpoint_commit(context):
    """Fault at the filesystem boundary; the original trainer is unchanged."""
    import os
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source = next((context.runtime.sibling_workspace("source") / "stages").glob("*.json"))
    original, changed = os.replace, []

    def replace_file(left, right):
        original(left, right)
        if Path(right).name.endswith("-resume.json") and not changed:
            source.write_bytes(source.read_bytes() + b" ")
            changed.append(True)

    with patch("os.replace", side_effect=replace_file):
        return execute_temporal_node(context)


def started_retry(tmp_path):
    order, jobs, repository = failed_upstream(tmp_path)
    return start_from((order, jobs, repository), "pending-child")


def start_from(source, run_id):
    order, jobs, repository = source
    guard = authority.prepare_recovery(repository, "source", order)
    proposal = proposed(order)
    proposal["job_id"] = run_id
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        ordinary_recovery=guard["ordinary_recovery"])
    (jobs / run_id).mkdir()
    authority.require_dispatch(repository, run_id)
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    return order, jobs, repository, registered, token


def node_context(order, jobs, registered, token, *, component="PODReducer", upstream=None):
    context = context_for(order, jobs, registered["job_id"], component=component, upstream=upstream)
    return replace(context, runtime=replace(context.runtime, metadata={**context.runtime.metadata,
        "resume_source_run_id": "source", FIELD: deepcopy(registered[FIELD]),
        "ordinary_launch_token": token, "executor": "node_process"}))


def execute(context, store):
    request = NodeExecutionRequest(request_id=f"{context.runtime.run_id}:{context.stage_id}:{context.node_id}",
                                   envelope=context.envelope, runtime=context.runtime)
    return NodeProcessExecutor(timeout_seconds=30).execute(build_production_node_runner_registry(context.component),
                                                          request, observer=store)


def completed_phase_retry(tmp_path):
    order, jobs, repository, registered, token = started_retry(tmp_path)
    try:
        before = snapshot(jobs / "source")
        store = StageManifestStore(jobs / "pending-child/stages")
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        result = execute(network, store)
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})
    assert snapshot(jobs / "source") == before
    return jobs, registered, network, result


def test_first_training_retains_failed_phase_in_complete_checkpoint(tmp_path):
    jobs, registered, network, result = completed_phase_retry(tmp_path)
    before = snapshot(jobs / "source")
    report = inspect_temporal_checkpoint_isolated(network)
    assert report["completed_epoch"] == 2 and report["recovery_authorized"] is False
    checkpoint = RunCheckpointStore(jobs / "pending-child/checkpoints/in_progress", component=network.component,
        node_id=network.node_id, execution_fingerprint=network.execution_fingerprint, run_id="pending-child")
    payload, status = checkpoint.load(checkpoint.root)
    assert status == "restored"
    assert payload["s3_temporal_checkpoint"]["source_pretraining"] == registered[FIELD]
    assert "source_checkpoint" not in payload["s3_temporal_checkpoint"]
    progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    assert progress["resumed_from_epoch"] == 0
    assert progress["pretraining_source_job_id"] == "source"
    assert snapshot(jobs / "source") == before


def test_checkpoint_inspection_cannot_drop_or_change_pretraining_source(tmp_path):
    jobs, _, network, _ = completed_phase_retry(tmp_path)
    before = snapshot(jobs)
    for change in ("drop", "replace"):
        metadata = deepcopy(network.runtime.metadata)
        if change == "drop":
            metadata.pop(FIELD)
        else:
            metadata[FIELD]["manifest_sha256"] = "0" * 64
        context = replace(network, runtime=replace(network.runtime, metadata=metadata))
        with pytest.raises(ValueError):
            inspect_temporal_checkpoint_isolated(context)
        assert snapshot(jobs) == before


@pytest.fixture(scope="module")
def phase_source(tmp_path_factory):
    return failed_upstream(tmp_path_factory.mktemp("phase-execution-source"))


@pytest.mark.parametrize("fault", ["missing_claim", "changed_claim", "missing_source", "wrong_source",
    "missing_token", "nonce", "db", "executor", "device", "data", "mixed_checkpoint", "residue", "inline"])
def test_invalid_phase_execution_refuses_before_pod_fit(phase_source, fault):
    order, jobs, repository, registered, token = start_from(phase_source, "reject-" + fault)
    context = node_context(order, jobs, registered, token)
    metadata = deepcopy(context.runtime.metadata)
    root = jobs / registered["job_id"]
    residue = None
    if fault == "missing_claim":
        metadata.pop(FIELD)
    elif fault == "changed_claim":
        metadata[FIELD]["manifest_sha256"] = "0" * 64
    elif fault in {"missing_source", "wrong_source"}:
        metadata["resume_source_run_id"] = "" if fault == "missing_source" else "unrelated"
    elif fault == "missing_token":
        metadata.pop("ordinary_launch_token")
    elif fault == "nonce":
        metadata["ordinary_launch_token"]["nonce"] = "0" * 32
    elif fault == "db":
        metadata["ordinary_launch_token"]["db_path"] = str(jobs / "nonexistent.sqlite3")
    elif fault == "executor":
        metadata["executor"] = "inline"
    elif fault == "data":
        metadata["data_parameters"]["sequence_length"] = 1
    elif fault == "mixed_checkpoint":
        metadata["s3_temporal_checkpoint_claim"] = {"invented": True}
    elif fault == "residue":
        residue = root / "temporal" / hashlib.sha256(context.node_id.encode()).hexdigest()[:24] / "old.tmp"
        residue.parent.mkdir(parents=True)
        residue.write_bytes(b"synthetic uncommitted file must remain")
    context = replace(context, runtime=replace(context.runtime, metadata=metadata,
                      device="cuda:0" if fault == "device" else "cpu"))
    before = snapshot(jobs / "source")
    try:
        with pytest.raises((NodeExecutionError, ValueError)):
            if fault == "inline":
                build_production_node_runner_registry("PODReducer").execute_envelope(context.envelope, runtime=context.runtime)
            else:
                execute(context, StageManifestStore(root / "stages"))
        assert not list(root.rglob("*.pt")) and not (root / "checkpoints").exists()
        assert not (jobs / "nonexistent.sqlite3").exists()
        if residue is not None:
            assert residue.read_bytes() == b"synthetic uncommitted file must remain"
        assert snapshot(jobs / "source") == before
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(registered["job_id"]), "status": "failed"})


@pytest.mark.parametrize("fault", ["source_changed", "pod_changed", "missing_claim"])
def test_lstm_refuses_changed_phase_or_own_pod_before_training(phase_source, fault):
    order, jobs, repository, registered, token = start_from(phase_source, "lstm-reject-" + fault)
    root = jobs / registered["job_id"]
    store = StageManifestStore(root / "stages")
    pod = execute(node_context(order, jobs, registered, token), store)
    context = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                           upstream=pod.output_artifacts["coefficients"])
    saved = None
    if fault == "source_changed":
        pointer = next((jobs / "source/stages").glob("*.json"))
        saved = pointer, pointer.read_bytes()
        pointer.write_bytes(saved[1] + b" ")
    elif fault == "pod_changed":
        path = pod.output_artifacts["coefficients"].local_path()
        path.write_bytes(path.read_bytes() + b"synthetic changed POD")
    else:
        metadata = deepcopy(context.runtime.metadata)
        metadata.pop(FIELD)
        context = replace(context, runtime=replace(context.runtime, metadata=metadata))
    before = snapshot(jobs / "source")
    try:
        with pytest.raises(NodeExecutionError):
            execute(context, store)
        assert not (root / "checkpoints/in_progress").exists()
        assert not list(root.rglob("model.pt"))
        assert snapshot(jobs / "source") == before
    finally:
        try:
            authority.returned(token)
            repository.upsert_run({**repository.get_run(registered["job_id"]), "status": "failed"})
        finally:
            if saved is not None:
                saved[0].write_bytes(saved[1])


def test_phase_change_after_checkpoint_commit_preserves_partial_without_success(phase_source):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry

    order, jobs, repository, registered, token = start_from(phase_source, "changed-after-epoch")
    root = jobs / registered["job_id"]
    store = StageManifestStore(root / "stages")
    pod = execute(node_context(order, jobs, registered, token), store)
    context = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                           upstream=pod.output_artifacts["coefficients"])
    request = NodeExecutionRequest(request_id=f"{context.runtime.run_id}:{context.stage_id}:{context.node_id}",
                                   envelope=context.envelope, runtime=context.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("LSTMBlackbox", change_source_after_checkpoint_commit))
    source = next((jobs / "source/stages").glob("*.json"))
    saved = source.read_bytes()
    try:
        with pytest.raises(NodeExecutionError):
            NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
        assert source.read_bytes() == saved + b" "
        pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        assert manifest["completed_epoch"] == 1
        assert (pointer.parent / manifest["checkpoint_file"]).is_file()
        assert not list(root.rglob("model.pt"))
    finally:
        try:
            authority.returned(token)
            repository.upsert_run({**repository.get_run(registered["job_id"]), "status": "failed"})
        finally:
            source.write_bytes(saved)
